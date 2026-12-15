"""Cross-NUMA (SYS) NCCL & Single-Shot FP8+Routing EP8 collective microbenchmark.

Run on 8 idle GPUs (or 4 cross-NUMA GPUs via CUDA_VISIBLE_DEVICES=0,1,4,5 --nproc_per_node=4):
    torchrun --standalone --nproc_per_node=8 benchmarks/bench_nccl_topo.py

Sweeps:
1. TP4 AllReduce (intra-NUMA NODE, B=1, 16, 64, 128 x 4096 BF16)
2. EP8 Dispatch: Legacy 3-shot BF16 AllGather (8240 B/row, 3 NCCL calls)
   vs Single-Shot FP8+Routing AllGather (4176 B/row, 1 NCCL call!)
3. EP8 Combine: ReduceScatter (4096 FP32 vs BF16)
"""

from __future__ import annotations

import os
import time
import torch
import torch.distributed as dist

from dsv4_vllm.distributed.numa import bind_rank_to_gpu_numa
from dsv4_vllm.kernels.fp8 import activate as fp8_activate
from dsv4_vllm.kernels.sm120_fp4_ops import sm120_fp4_ops


def bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def main() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "8"))
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)

    numa_info = bind_rank_to_gpu_numa(local_rank) if os.environ.get("DSV4_NUMA_BIND", "1") == "1" else {"bound": False}
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()

    if rank == 0:
        print(
            f"[bench_nccl_topo] world={world_size}, numa_bind={numa_info.get('bound')}, "
            f"NCCL_PROTO={os.environ.get('NCCL_PROTO', 'auto')}, "
            f"NCCL_ALGO={os.environ.get('NCCL_ALGO', 'auto')}, "
            f"NCCL_P2P_LEVEL={os.environ.get('NCCL_P2P_LEVEL', 'auto')}",
            flush=True,
        )

    ops = sm120_fp4_ops()
    H, K = 4096, 6

    if rank == 0:
        print("\n=== EP Dispatch: 3-shot BF16 AllGather vs Single-Shot FP8+Routing AllGather ===")
        print(f"{'ep_rows':>8s} | {'3-shot BF16':>12s} | {'1-shot FP8+R':>12s} | {'Speedup':>8s} | {'Saved/43L':>10s}")
        print("-" * 62)

    for local_rows in [1, 4, 16, 32, 64, 128]:
        ep_rows = local_rows * world_size
        x = torch.randn((local_rows, H), dtype=torch.bfloat16, device=dev)
        w = torch.softmax(torch.randn((local_rows, K), device=dev), dim=-1).float()
        ids = torch.randint(0, 256, (local_rows, K), dtype=torch.int32, device=dev)
        q_loc, sf_loc = fp8_activate(x)

        out_x = torch.empty((ep_rows, H), dtype=torch.bfloat16, device=dev)
        out_w = torch.empty((ep_rows, K), dtype=torch.float32, device=dev)
        out_ids = torch.empty((ep_rows, K), dtype=torch.int32, device=dev)
        packed_sample = ops.pack_fp8_routing_comm(q_loc, sf_loc, w, ids)
        out_packed = torch.empty((ep_rows, packed_sample.size(1)), dtype=torch.uint8, device=dev)

        def run_3shot():
            dist.all_gather_into_tensor(out_x, x)
            dist.all_gather_into_tensor(out_w, w)
            dist.all_gather_into_tensor(out_ids, ids)

        def run_1shot_fp8():
            p = ops.pack_fp8_routing_comm(q_loc, sf_loc, w, ids)
            dist.all_gather_into_tensor(out_packed, p)
            _ = ops.unpack_fp8_routing_comm(out_packed, H, K)

        t3 = bench_us(run_3shot)
        t1 = bench_us(run_1shot_fp8)
        if rank == 0:
            saved_ms = (t3 - t1) * 43.0 / 1000.0
            print(f"{ep_rows:8d} | {t3:10.1f}us | {t1:10.1f}us | {t3/t1:7.2f}x | {saved_ms:+8.2f}ms")

    if rank == 0:
        print("\n=== EP Combine: ReduceScatter (4096 FP32 vs BF16) ===")
        print(f"{'ep_rows':>8s} | {'FP32 RS':>10s} | {'BF16 RS':>10s} | {'Speedup':>8s}")
        print("-" * 46)
    for local_rows in [1, 4, 16, 32, 64, 128]:
        ep_rows = local_rows * world_size
        in_f32 = torch.randn((ep_rows, H), dtype=torch.float32, device=dev)
        out_f32 = torch.empty((local_rows, H), dtype=torch.float32, device=dev)
        in_bf16 = torch.randn((ep_rows, H), dtype=torch.bfloat16, device=dev)
        out_bf16 = torch.empty((local_rows, H), dtype=torch.bfloat16, device=dev)
        tf32 = bench_us(lambda: dist.reduce_scatter_tensor(out_f32, in_f32))
        tbf16 = bench_us(lambda: dist.reduce_scatter_tensor(out_bf16, in_bf16))
        if rank == 0:
            print(f"{ep_rows:8d} | {tf32:8.1f}us | {tbf16:8.1f}us | {tf32/tbf16:7.2f}x")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
