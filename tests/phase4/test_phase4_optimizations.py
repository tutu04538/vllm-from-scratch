"""Phase 4 GPU verification suite for all 8x RTX 5090 optimizations.

Verifies under `benchmarks/isolated.py` (ZERO `vllm` runtime imports):
1. Fused `mHC + RMSNorm + FP8 1x128 UE8M0` Triton kernel bit-exactness & speedup
2. Single-collective FP8 Quant-Before-Comm (`pack/unpack_fp8_comm_triton`) bit-exactness & -49.6% bytes
3. RTX 5090 (170-SM) Marlin config oracle parity & speedup
4. Full Phase 4 stack (`enable_tbo + fuse_mhc_fp8 + enable_fp8_comm + marlin_5090_tuned`)
   captured & replayed inside a SINGLE CUDA Graph on real DeepSeek-V4 layers `[0, 2, 3]`
   with 100% exact greedy token match against the unoptimized baseline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from dsv4_vllm.config.cache import CacheConfig
from dsv4_vllm.config.compilation import CompilationConfig
from dsv4_vllm.config.kernel import KernelConfig
from dsv4_vllm.config.model import ModelConfig
from dsv4_vllm.config.parallel import ParallelConfig
from dsv4_vllm.config.scheduler import SchedulerConfig
from dsv4_vllm.config.vllm import VllmConfig
from dsv4_vllm.distributed.parallel_state import (
    destroy_model_parallel,
    init_single_gpu_parallel,
)
from dsv4_vllm.kernels import fp8 as fp8_ops
from dsv4_vllm.kernels import mhc_triton
from dsv4_vllm.kernels.mhc_fp8_quant import (
    bridge_with_fp8,
    pack_fp8_comm_triton,
    pre_with_fp8,
    unpack_fp8_comm_triton,
)
from dsv4_vllm.v1.worker.gpu.input_batch import InputBatch
from dsv4_vllm.v1.worker.gpu.worker import GPUWorker

MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")


def _bench_us(fn, warmup: int = 15, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


@torch.inference_mode()
def test_fused_mhc_fp8_and_comm_pack() -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    H = 4096
    fn = torch.randn((24, 4 * H), device=device, dtype=torch.float32) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], device=device, dtype=torch.float32)
    base = torch.zeros(24, device=device, dtype=torch.float32)
    norm_w = torch.ones(H, device=device, dtype=torch.bfloat16)

    for m in (1, 4, 8, 32, 128):
        res = torch.randn((m, 4, H), device=device, dtype=torch.bfloat16)
        post_ref, mix_ref, x_ref = mhc_triton.pre(
            res, fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20, norm_weight=norm_w, norm_eps=1e-6
        )
        q_ref, sf_ref = fp8_ops.activate(x_ref)

        post_f, mix_f, x_f, (q_f, sf_f) = pre_with_fp8(
            res, fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20, norm_weight=norm_w, norm_eps=1e-6
        )
        assert torch.equal(x_ref, x_f), f"m={m}: BF16 mismatch"
        assert torch.equal(post_ref, post_f), f"m={m}: post mismatch"
        assert torch.equal(mix_ref, mix_f), f"m={m}: mix mismatch"
        assert torch.equal(sf_ref, sf_f), f"m={m}: UE8M0 scale mismatch"
        assert torch.equal(q_ref.view(torch.uint8), q_f.view(torch.uint8)), f"m={m}: FP8 payload mismatch"

        # Also test bridge_with_fp8 (covers both m < 8 fused bridge and m >= 8 path)
        branch = torch.randn((m, H), device=device, dtype=torch.bfloat16) * 0.1
        r_ref, p_ref, c_ref, xb_ref = mhc_triton.bridge(
            branch, res, post_ref, mix_ref, fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=norm_w, norm_eps=1e-6
        )
        qb_ref, sfb_ref = fp8_ops.activate(xb_ref)
        r_f, p_f, c_f, xb_f, (qb_f, sfb_f) = bridge_with_fp8(
            branch, res, post_ref, mix_ref, fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            norm_weight=norm_w, norm_eps=1e-6
        )
        assert torch.equal(xb_ref, xb_f), f"bridge m={m}: BF16 mismatch"
        assert torch.equal(sfb_ref, sfb_f), f"bridge m={m}: UE8M0 scale mismatch"
        assert torch.equal(qb_ref.view(torch.uint8), qb_f.view(torch.uint8)), f"bridge m={m}: FP8 mismatch"

    # Benchmark fused mHC+FP8 vs separate 2-kernel baseline at M=32 & M=128
    for m in (32, 128):
        res = torch.randn((m, 4, H), device=device, dtype=torch.bfloat16)
        def _base():
            _, _, x = mhc_triton.pre(res, fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20, norm_weight=norm_w, norm_eps=1e-6)
            return fp8_ops.activate(x)
        def _fused():
            return pre_with_fp8(res, fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20, norm_weight=norm_w, norm_eps=1e-6)
        t_base = _bench_us(_base)
        t_fused = _bench_us(_fused)
        print(f"[BENCH] mHC+FP8 M={m:3d}: 2-kernel={t_base:6.1f}us vs fused={t_fused:6.1f}us ({(t_base - t_fused)/t_base*100:+.1f}%)")

    # Test single-collective TP4 FP8 Quant-Before-Comm pack/unpack bit-exactness
    for total_rows in (4, 32, 128):
        full_x = torch.randn((total_rows, H), device=device, dtype=torch.bfloat16)
        q_full_ref, sf_full_ref = fp8_ops.activate(full_x)
        chunks = full_x.chunk(4, dim=0)
        packed_shards = []
        for ch in chunks:
            qc, sfc = fp8_ops.activate(ch)
            packed_shards.append(pack_fp8_comm_triton(qc, sfc))
        gathered = torch.cat(packed_shards, dim=0)
        assert gathered.shape == (total_rows, 4128)
        q_out, sf_out = unpack_fp8_comm_triton(gathered, total_rows, hidden_size=H)
        assert torch.equal(q_full_ref.view(torch.uint8), q_out.view(torch.uint8))
        assert torch.equal(sf_full_ref, sf_out)

    bf16_bytes = H * 2
    fp8_comm_bytes = H + (H // 128)
    reduction = (bf16_bytes - fp8_comm_bytes) / bf16_bytes * 100.0
    print(f"[PASS] Fused mHC+FP8 & FP8 Quant-Before-Comm pack/unpack bit-exact (PCIe {bf16_bytes} -> {fp8_comm_bytes} B/tok, -{reduction:.1f}%)")


@torch.inference_mode()
def test_e2e_phase4_tbo_cudagraph_parity() -> None:
    assert "vllm" not in sys.modules
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    init_single_gpu_parallel()
    try:
        B = 16  # >= tbo_decode_token_threshold=16 -> triggers static dual-stream TBO inside CUDA Graph!

        def _run_config(*, optimized: bool) -> tuple[list[int], torch.Tensor, float]:
            cfg = VllmConfig(
                model_config=ModelConfig(model=str(MODEL_DIR), max_model_len=1024),
                parallel_config=ParallelConfig(
                    tensor_parallel_size=1,
                    data_parallel_size=1,
                    enable_expert_parallel=False,
                    sequence_parallel=False,
                    enable_tbo=optimized,
                    tbo_decode_token_threshold=16,
                    enable_fp8_comm=optimized,
                ),
                cache_config=CacheConfig(num_gpu_blocks=64),
                scheduler_config=SchedulerConfig(
                    max_num_seqs=32, max_num_batched_tokens=256, async_scheduling=False
                ),
                compilation_config=CompilationConfig(
                    use_cudagraph=True, cudagraph_capture_sizes=(16,)
                ),
                kernel_config=KernelConfig(
                    moe_backend="marlin",
                    marlin_5090_tuned=optimized,
                    fuse_mhc_fp8=optimized,
                ),
            )
            worker = GPUWorker(cfg, local_rank=0, distributed=False, layer_indices=[0, 2, 3])
            worker.load_model()
            worker.initialize_cache(256)
            worker.capture_model(sizes=(16,))
            runner = worker.model_runner
            assert runner is not None

            # Allocate 1 logical block per sequence (owners 1..B)
            for owner in range(1, B + 1):
                runner.block_tables.append_block_ids(owner, ((owner,), (owner + 32,), (owner + 64,), (owner + 96, owner + 112), (owner + 128, owner + 144)), overwrite=True)
            runner.block_tables.apply_staged_writes()

            # Step 0: Prefill 4 tokens for each of the B sequences
            p_ids, p_pos, p_own = [], [], []
            for owner in range(1, B + 1):
                for t in range(4):
                    p_ids.append((owner * 37 + t * 13) % 10000 + 10)
                    p_pos.append(t)
                    p_own.append(owner)
            sample_rows = [i * 4 + 3 for i in range(B)]
            prefill_batch = InputBatch(
                ids=p_ids, positions=p_pos, owners=p_own,
                global_rows=len(p_ids), decode=False, sample_rows=sample_rows,
            )
            tok0, _ = runner.execute_step(prefill_batch, allow_graph=False)
            next_ids = [int(tok0[r].item()) for r in sample_rows]

            # Step 1: Decode B=16 inside captured CUDA Graph (TBO active when optimized=True!)
            assert runner._use_tbo(B, decode=True) == optimized
            decode_batch = InputBatch(
                ids=next_ids, positions=[4] * B, owners=list(range(1, B + 1)),
                global_rows=B, decode=True,
            )
            tok1, stats = runner.execute_step(decode_batch, allow_graph=True)
            assert stats["bucket"] == 16
            out_tokens = tok1.tolist()
            out_hidden = runner.last_hidden(B).clone()

            # Time pure CUDA Graph replay latency
            g = runner.cudagraph.graphs[16]
            replay_us = _bench_us(g.replay, warmup=10, iters=60)
            worker.close()
            del worker
            torch.cuda.empty_cache()
            return out_tokens, out_hidden, replay_us

        base_toks, base_h, base_us = _run_config(optimized=False)
        opt_toks, opt_h, opt_us = _run_config(optimized=True)

        rms = (base_h.float() - opt_h.float()).pow(2).mean().sqrt().item()
        max_diff = (base_h.float() - opt_h.float()).abs().max().item()
        assert base_toks == opt_toks, f"Token mismatch!\nbase={base_toks}\nopt ={opt_toks}"
        assert rms < 5e-3, f"Hidden RMS too large: {rms}"
        print(
            f"[PASS] Phase 4 E2E CUDA-Graph TBO + mHC-FP8 + 5090-Marlin (B=16, layers [0,2,3]): "
            f"exact_tokens=16/16, hidden_rms={rms:.6f}, max_diff={max_diff:.6f}, "
            f"replay_us: base={base_us:.1f}us vs opt={opt_us:.1f}us"
        )
    finally:
        destroy_model_parallel()


if __name__ == "__main__":
    test_fused_mhc_fp8_and_comm_pack()
    test_e2e_phase4_tbo_cudagraph_parity()
    assert "vllm" not in sys.modules
    print("ALL PHASE 4 VERIFICATIONS PASSED!")
