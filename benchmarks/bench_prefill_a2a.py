"""Correctness + latency microbenchmark: FP8 AllGather+ReduceScatter vs Prefill FP8 All-to-All.

Supports:
- Single-GPU simulated EP8 exactness & local pack/dedup/scatter overhead test:
    CUDA_VISIBLE_DEVICES=7 python3 benchmarks/bench_prefill_a2a.py --single-gpu
- Multi-GPU real NCCL cross-NUMA benchmark (e.g. 4 idle GPUs across NUMA 0 & NUMA 1):
    CUDA_VISIBLE_DEVICES=2,3,6,7 torchrun --nproc_per_node=4 --master_port=29711 benchmarks/bench_prefill_a2a.py
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist

from dsv4_vllm.distributed.numa import bind_rank_to_gpu_numa
from dsv4_vllm.kernels.fp8 import activate as fp8_activate
from dsv4_vllm.kernels.sm120_fp4_ops import sm120_fp4_ops


def _fake_local_expert_fn(
    q: torch.Tensor,
    sf: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    first_expert: int,
    num_local_experts: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Deterministic linear proxy for local experts: out[i] = sum_{e in local} w * (e+1)/256 * q[i]."""
    m, h = q.shape
    if m == 0:
        return torch.empty((0, h), dtype=out_dtype, device=q.device)
    # Approximate dequant just using q.float() so both paths receive identical inputs
    in_local = (ids >= first_expert) & (ids < first_expert + num_local_experts)
    coeff = (weights.float() * ((ids.float() + 1.0) / 256.0) * in_local.float()).sum(dim=1, keepdim=True)
    return (q.float() * (coeff / 128.0)).to(out_dtype)


def run_single_gpu_test() -> None:
    device = torch.device("cuda", 0)
    ops = sm120_fp4_ops()
    ep_size = 8
    num_experts = 256
    experts_per_rank = num_experts // ep_size
    h, k = 4096, 8
    m_loc = 256

    torch.manual_seed(42)
    xs = [torch.randn((m_loc, h), dtype=torch.bfloat16, device=device) for _ in range(ep_size)]
    ws = [torch.softmax(torch.randn((m_loc, k), device=device), dim=-1).float() for _ in range(ep_size)]
    ids = [torch.argsort(torch.rand((m_loc, num_experts), device=device), dim=-1)[:, :k].to(torch.int32) for _ in range(ep_size)]

    # Reference: AllGather + ReduceScatter across simulated EP8
    q_all = []
    sf_all = []
    for r in range(ep_size):
        q, sf = fp8_activate(xs[r])
        q_all.append(q)
        sf_all.append(sf)
    all_q = torch.cat(q_all, dim=0)
    all_sf = torch.cat(sf_all, dim=0)
    all_w = torch.cat(ws, dim=0)
    all_id = torch.cat(ids, dim=0)

    ref_total = torch.zeros((ep_size * m_loc, h), dtype=torch.float32, device=device)
    for r in range(ep_size):
        lo = _fake_local_expert_fn(all_q, all_sf, all_w, all_id, r * experts_per_rank, experts_per_rank, torch.bfloat16)
        ref_total += lo.float()
    ref_outs = [ref_total[r * m_loc : (r + 1) * m_loc].to(torch.bfloat16) for r in range(ep_size)]

    # Simulated Deduplicated FP8 All-to-All Dispatch + Combine
    packed_per_rank = []
    send_idx_per_rank = []
    splits_mat = [[0] * ep_size for _ in range(ep_size)]
    for r in range(ep_size):
        dst_ranks = ids[r].to(torch.long) // experts_per_rank
        hit = torch.zeros((m_loc, ep_size), dtype=torch.bool, device=device)
        hit.scatter_(1, dst_ranks, True)
        hit_t = hit.t().contiguous()
        sc = hit_t.sum(dim=1).tolist()
        splits_mat[r] = sc
        send_tok_idx = torch.nonzero(hit_t, as_tuple=False)[:, 1]
        send_idx_per_rank.append(send_tok_idx)
        packed = ops.pack_fp8_routing_comm(q_all[r].contiguous(), sf_all[r], ws[r].contiguous(), ids[r].contiguous())
        packed_per_rank.append(packed.index_select(0, send_tok_idx))

    # Exchange dispatch buffers
    recv_per_rank = []
    for dst in range(ep_size):
        chunks = []
        for src in range(ep_size):
            off = sum(splits_mat[src][:dst])
            cnt = splits_mat[src][dst]
            chunks.append(packed_per_rank[src][off : off + cnt])
        recv_per_rank.append(torch.cat(chunks, dim=0))

    # Local compute
    local_outs = []
    for dst in range(ep_size):
        rq, rsf, rw, rid = ops.unpack_fp8_routing_comm(recv_per_rank[dst], h, k)
        local_outs.append(_fake_local_expert_fn(rq, rsf, rw, rid, dst * experts_per_rank, experts_per_rank, torch.bfloat16))

    # Exchange combine buffers & scatter-add
    max_err = 0.0
    total_sent = sum(sum(row) for row in splits_mat)
    for src in range(ep_size):
        chunks = []
        for dst in range(ep_size):
            off = sum(splits_mat[s][dst] for s in range(src))
            cnt = splits_mat[src][dst]
            chunks.append(local_outs[dst][off : off + cnt])
        recv_back = torch.cat(chunks, dim=0)
        out = torch.zeros((m_loc, h), dtype=torch.bfloat16, device=device)
        out.index_add_(0, send_idx_per_rank[src], recv_back)
        err = (out.float() - ref_outs[src].float()).abs().max().item()
        max_err = max(max_err, err)

    ratio = total_sent / (ep_size * ep_size * m_loc)
    print(f"[Single-GPU Simulated EP8 Exactness] max_abs_err={max_err:.6f}, token_traffic_ratio={ratio:.3f} (-{(1-ratio)*100:.1f}% bytes!)")
    assert max_err <= 0.05, f"Mismatch too high: {max_err}"

    # Local GPU overhead microbenchmark for dedup+pack+index_select+index_add at M_loc=1024 (EP8 M=8192)
    m_bench = 1024
    x_b = torch.randn((m_bench, h), dtype=torch.bfloat16, device=device)
    w_b = torch.softmax(torch.randn((m_bench, k), device=device), dim=-1).float()
    id_b = torch.argsort(torch.rand((m_bench, num_experts), device=device), dim=-1)[:, :k].to(torch.int32)
    q_b, sf_b = fp8_activate(x_b)
    for _ in range(5):
        dst_r = id_b.to(torch.long) // experts_per_rank
        hit = torch.zeros((m_bench, ep_size), dtype=torch.bool, device=device)
        hit.scatter_(1, dst_r, True)
        hit_t = hit.t().contiguous()
        idx = torch.nonzero(hit_t, as_tuple=False)[:, 1]
        p = ops.pack_fp8_routing_comm(q_b.contiguous(), sf_b, w_b.contiguous(), id_b.contiguous())
        sb = p.index_select(0, idx)
        rb = torch.empty((idx.numel(), h), dtype=torch.bfloat16, device=device)
        o = torch.zeros((m_bench, h), dtype=torch.bfloat16, device=device)
        o.index_add_(0, idx, rb)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        dst_r = id_b.to(torch.long) // experts_per_rank
        hit = torch.zeros((m_bench, ep_size), dtype=torch.bool, device=device)
        hit.scatter_(1, dst_r, True)
        hit_t = hit.t().contiguous()
        idx = torch.nonzero(hit_t, as_tuple=False)[:, 1]
        p = ops.pack_fp8_routing_comm(q_b.contiguous(), sf_b, w_b.contiguous(), id_b.contiguous())
        sb = p.index_select(0, idx)
        o = torch.zeros((m_bench, h), dtype=torch.bfloat16, device=device)
        o.index_add_(0, idx, rb)
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"[Single-GPU Local A2A Overhead @ M_loc=1024 (EP8 M=8192)] {us:.1f} us/layer (43 layers = {us*43/1000:.2f} ms)")


def run_dist_bench() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    bind_rank_to_gpu_numa(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    ws = dist.get_world_size()
    device = torch.device("cuda", local_rank)
    ops = sm120_fp4_ops()

    h, k = 4096, 8
    num_experts = 256
    experts_per_rank = num_experts // ws

    # Verify numerical equivalence across real NCCL ranks first!
    torch.manual_seed(100 + rank)
    m_test = 256
    x = torch.randn((m_test, h), dtype=torch.bfloat16, device=device)
    w = torch.softmax(torch.randn((m_test, k), device=device), dim=-1).float()
    ids = torch.argsort(torch.rand((m_test, num_experts), device=device), dim=-1)[:, :k].to(torch.int32)
    q, sf = fp8_activate(x)

    # Path 1: AllGather + ReduceScatter
    packed_loc = ops.pack_fp8_routing_comm(q.contiguous(), sf, w.contiguous(), ids.contiguous())
    gathered = torch.empty((ws * m_test, packed_loc.size(1)), dtype=torch.uint8, device=device)
    dist.all_gather_into_tensor(gathered, packed_loc)
    aq, asf, aw, aid = ops.unpack_fp8_routing_comm(gathered, h, k)
    loc_ag = _fake_local_expert_fn(aq, asf, aw, aid, rank * experts_per_rank, experts_per_rank, torch.bfloat16)
    out_ag = torch.empty((m_test, h), dtype=torch.bfloat16, device=device)
    dist.reduce_scatter_tensor(out_ag, loc_ag)

    # Path 2: Deduplicated FP8 All-to-All Dispatch + Combine
    dst_ranks = ids.to(torch.long) // experts_per_rank
    hit = torch.zeros((m_test, ws), dtype=torch.bool, device=device)
    hit.scatter_(1, dst_ranks, True)
    hit_t = hit.t().contiguous()
    send_counts = hit_t.sum(dim=1)
    send_tok_idx = torch.nonzero(hit_t, as_tuple=False)[:, 1]
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    ch = torch.cat((send_counts, recv_counts)).tolist()
    s_splits, r_splits = ch[:ws], ch[ws:]
    send_buf = packed_loc.index_select(0, send_tok_idx)
    recv_buf = torch.empty((sum(r_splits), packed_loc.size(1)), dtype=torch.uint8, device=device)
    dist.all_to_all_single(recv_buf, send_buf, output_split_sizes=r_splits, input_split_sizes=s_splits)
    rq, rsf, rw, rid = ops.unpack_fp8_routing_comm(recv_buf, h, k)
    loc_a2a = _fake_local_expert_fn(rq, rsf, rw, rid, rank * experts_per_rank, experts_per_rank, torch.bfloat16)
    recv_back = torch.empty((sum(s_splits), h), dtype=torch.bfloat16, device=device)
    dist.all_to_all_single(recv_back, loc_a2a, output_split_sizes=s_splits, input_split_sizes=r_splits)
    out_a2a = torch.zeros((m_test, h), dtype=torch.bfloat16, device=device)
    out_a2a.index_add_(0, send_tok_idx, recv_back)

    max_err = (out_ag.float() - out_a2a.float()).abs().max().item()
    if rank == 0:
        print(f"[NCCL {ws}-GPU Cross-NUMA Correctness] max_abs_err={max_err:.6f}")
    assert max_err <= 0.05, f"Rank {rank} mismatch: {max_err}"

    # Pure comm benchmark across M_total = 1024, 2048, 4096, 8192 (both uniform top-8 & grouped top-8)
    for mode_name, max_ranks_per_tok in (("uniform_top8", ws), ("grouped_4ranks", min(4, ws))):
        if rank == 0:
            print(f"\n=== NCCL {ws}-GPU Comm Benchmark ({mode_name}) ===")
        for m_total in (1024, 2048, 4096, 8192):
            m_loc = m_total // ws
            x = torch.randn((m_loc, h), dtype=torch.bfloat16, device=device)
            w = torch.softmax(torch.randn((m_loc, k), device=device), dim=-1).float()
            if max_ranks_per_tok == ws:
                ids = torch.argsort(torch.rand((m_loc, num_experts), device=device), dim=-1)[:, :k].to(torch.int32)
            else:
                # Simulate group-limited routing (e.g. 4 ranks max per token)
                base_r = torch.randint(0, ws, (m_loc, 1), device=device)
                off_r = torch.randint(0, max_ranks_per_tok, (m_loc, k), device=device)
                rk = (base_r + off_r) % ws
                exp_in_r = torch.randint(0, experts_per_rank, (m_loc, k), device=device)
                ids = (rk * experts_per_rank + exp_in_r).to(torch.int32)
            q, sf = fp8_activate(x)
            loc_dummy_ag = torch.randn((m_total, h), dtype=torch.bfloat16, device=device)
            out_ag = torch.empty((m_loc, h), dtype=torch.bfloat16, device=device)

            def step_ag():
                pk = ops.pack_fp8_routing_comm(q.contiguous(), sf, w.contiguous(), ids.contiguous())
                g = torch.empty((m_total, pk.size(1)), dtype=torch.uint8, device=device)
                dist.all_gather_into_tensor(g, pk)
                ops.unpack_fp8_routing_comm(g, h, k)
                dist.reduce_scatter_tensor(out_ag, loc_dummy_ag)

            def step_a2a():
                dst_r = ids.to(torch.long) // experts_per_rank
                hit = torch.zeros((m_loc, ws), dtype=torch.bool, device=device)
                hit.scatter_(1, dst_r, True)
                hit_t = hit.t().contiguous()
                sc = hit_t.sum(dim=1)
                idx = torch.nonzero(hit_t, as_tuple=False)[:, 1]
                rc = torch.empty_like(sc)
                dist.all_to_all_single(rc, sc)
                ch = torch.cat((sc, rc)).tolist()
                ss, rs = ch[:ws], ch[ws:]
                pk = ops.pack_fp8_routing_comm(q.contiguous(), sf, w.contiguous(), ids.contiguous())
                sb = pk.index_select(0, idx)
                rb = torch.empty((sum(rs), pk.size(1)), dtype=torch.uint8, device=device)
                dist.all_to_all_single(rb, sb, output_split_sizes=rs, input_split_sizes=ss)
                ops.unpack_fp8_routing_comm(rb, h, k)
                loc_d = torch.empty((sum(rs), h), dtype=torch.bfloat16, device=device)
                rback = torch.empty((sum(ss), h), dtype=torch.bfloat16, device=device)
                dist.all_to_all_single(rback, loc_d, output_split_sizes=ss, input_split_sizes=rs)
                o = torch.zeros((m_loc, h), dtype=torch.bfloat16, device=device)
                o.index_add_(0, idx, rback)

            for _ in range(3):
                step_ag()
                step_a2a()
            torch.cuda.synchronize()
            dist.barrier()

            iters = 15
            t0 = time.perf_counter()
            for _ in range(iters):
                step_ag()
            torch.cuda.synchronize()
            ag_ms = (time.perf_counter() - t0) * 1000.0 / iters

            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters):
                step_a2a()
            torch.cuda.synchronize()
            a2a_ms = (time.perf_counter() - t0) * 1000.0 / iters

            if rank == 0:
                speedup = ag_ms / a2a_ms
                print(f"  M_total={m_total:4d} (M_loc={m_loc:4d}): AG+RS={ag_ms:.3f}ms  FP8-A2A={a2a_ms:.3f}ms  speedup={speedup:.2f}x  (43-layer delta={(ag_ms-a2a_ms)*43:+.1f}ms)")

    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--single-gpu", action="store_true")
    args = p.parse_args()
    if args.single_gpu:
        run_single_gpu_test()
    else:
        run_dist_bench()
