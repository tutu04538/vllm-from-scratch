"""Stage 3 verification: SM120 native FP8 x MXFP4 W4A8 + Shared-Weight DeepGEMM Hybrid MoE.

Verifies under `benchmarks/isolated.py` (ZERO runtime `vllm` imports):
1. Full Layer-3 EP8 32-expert accuracy & speedup table (`M = 1..3072`) vs 5090-Tuned Marlin & DeepGEMM
   (testing both `apply()` and zero-quant `apply_fp8()` + `M=3072` shared-weight DeepGEMM Prefill)
2. Full 3-layer DeepSeek-V4 (`[0, 2, 3]`) E2E Prefill + CUDA-Graph Decode (with `fuse_mhc_fp8`)
   parity against SM120-FP4 and DeepGEMM.
"""
from __future__ import annotations

import gc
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
from dsv4_vllm.kernels.fp8 import activate as fp8_activate
from dsv4_vllm.model_executor.layers.fused_moe import FusedMoEConfig, FusedMoEParallelConfig
from dsv4_vllm.model_executor.layers.fused_moe.experts.deep_gemm import DeepGemmMxfp4Experts
from dsv4_vllm.model_executor.layers.fused_moe.experts.marlin import MarlinMxfp4Experts
from dsv4_vllm.model_executor.layers.fused_moe.experts.sm120_fp4 import Sm120Mxfp4W4A8Experts
from dsv4_vllm.model_executor.models.deepseek_v4.weight_loader import (
    load_layer_weights,
    load_weight_map,
)
from dsv4_vllm.v1.worker.gpu.worker import GPUWorker
from tests.phase4.decode_parity import run_greedy_decode

MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")


def bench_us(fn, warmup=12, iters=45) -> float:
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
def test_captured_scratch_survives_eager_growth() -> None:
    import weakref

    device = torch.device("cuda:0")
    cfg = FusedMoEConfig(
        256, 32, 0, 6, 4096, 2048, 10.0, 2.5, "sm120_fp4",
        FusedMoEParallelConfig(4, 2, 8, 0, True),
    )
    experts = Sm120Mxfp4W4A8Experts(cfg, device)
    experts._ensure_scratch(128)
    old = weakref.ref(experts._num_padded)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        experts._ensure_scratch(128)
        experts._num_padded.fill_(1234)
    experts._ensure_scratch(experts._cap_m + 1)
    assert old() is not None and old() is not experts._num_padded
    experts._num_padded.fill_(56)
    graph.replay()
    assert old().item() == 1234 and experts._num_padded.item() == 56


@torch.inference_mode()
def test_layer3_ep8_roofline_and_parity() -> None:
    device = torch.device("cuda:0")
    mc = ModelConfig(model=str(MODEL_DIR), max_model_len=1024)
    wmap = load_weight_map(MODEL_DIR)
    tensors, _, _ = load_layer_weights(MODEL_DIR, 3, mc.n_routed_experts, device, weight_map=wmap)
    local_range = range(0, 32)
    w1s = [tensors[f"ffn.experts.{e}.w1.weight"] for e in local_range]
    w3s = [tensors[f"ffn.experts.{e}.w3.weight"] for e in local_range]
    w2s = [tensors[f"ffn.experts.{e}.w2.weight"] for e in local_range]
    s1s = [tensors[f"ffn.experts.{e}.w1.scale"] for e in local_range]
    s3s = [tensors[f"ffn.experts.{e}.w3.scale"] for e in local_range]
    s2s = [tensors[f"ffn.experts.{e}.w2.scale"] for e in local_range]

    moe_cfg = FusedMoEConfig(
        num_experts=256, num_local_experts=32, first_local_expert=0, top_k=6,
        hidden_dim=4096, intermediate_size=2048, swiglu_limit=mc.swiglu_limit,
        routed_scaling_factor=mc.routed_scaling_factor, moe_backend="sm120_fp4",
        parallel_config=FusedMoEParallelConfig(1, 1, 8, 0, False),
        marlin_5090_tuned=True,
    )
    marlin = MarlinMxfp4Experts(moe_cfg, device)
    marlin.load_local_experts(w1s, w3s, w2s, s1s, s3s, s2s)
    dg = DeepGemmMxfp4Experts(moe_cfg, device, dispatch_mode="contiguous")
    dg.load_local_experts(w1s, w3s, w2s, s1s, s3s, s2s)
    sm120 = Sm120Mxfp4W4A8Experts(moe_cfg, device)
    sm120.load_local_experts(w1s, w3s, w2s, s1s, s3s, s2s)

    torch.manual_seed(0)
    print(f"{'M':>5} | {'Marlin-5090':>11} | {'SM120 apply':>11} | {'SM120 fp8':>11} | {'Speedup(fp8)':>12} | {'vs DG RMS':>10} | {'Path':>10}")
    print("-" * 92)
    for M in (1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 3072):
        x = torch.randn((M, 4096), device=device, dtype=torch.bfloat16) * 0.1
        topk_ids = torch.randint(0, 256, (M, 6), device=device, dtype=torch.int32)
        topk_weights = torch.softmax(torch.randn((M, 6), device=device, dtype=torch.float32), dim=-1)
        a_q, a_sf = fp8_activate(x)

        ref_dg = dg.apply(x, topk_weights, topk_ids)
        out_sm = sm120.apply(x, topk_weights, topk_ids)
        out_fp8 = sm120.apply_fp8(a_q, a_sf, topk_weights, topk_ids)
        assert (out_sm.float() - out_fp8.float()).pow(2).mean().sqrt().item() < 2e-4

        rms_dg = (out_sm.float() - ref_dg.float()).pow(2).mean().sqrt().item()
        if M in (64, 3072):
            for _ in range(4):
                repeated = sm120.apply_fp8(a_q, a_sf, topk_weights, topk_ids)
                assert torch.equal(out_fp8.view(torch.int16), repeated.view(torch.int16))
        assert rms_dg < 5e-4, f"M={M}: RMS vs DeepGEMM too high: {rms_dg}"

        t_m = bench_us(lambda: marlin.apply(x, topk_weights, topk_ids))
        t_s = bench_us(lambda: sm120.apply(x, topk_weights, topk_ids))
        t_f = bench_us(lambda: sm120.apply_fp8(a_q, a_sf, topk_weights, topk_ids))
        path = "DeepGEMM" if sm120._should_use_prefill_deepgemm(M, 6) else "SM120-K256"
        print(f"{M:5d} | {t_m:9.1f}us | {t_s:9.1f}us | {t_f:9.1f}us | {t_m/t_f:11.2f}x | {rms_dg:10.6f} | {path:>10}")

    del marlin, dg, sm120, tensors
    torch.cuda.empty_cache()
    print("[PASS] Layer-3 EP8 SM120-FP4 W4A8 + Shared-Weight DeepGEMM Prefill roofline & parity!")


@torch.inference_mode()
def test_e2e_3layer_cudagraph_parity() -> None:
    B = 16

    def _run(moe_backend: str, *, opt: bool):
        cfg = VllmConfig(
            model_config=ModelConfig(model=str(MODEL_DIR), max_model_len=1024),
            parallel_config=ParallelConfig(
                tensor_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
                sequence_parallel=False,
                enable_fp8_comm=opt,
            ),
            cache_config=CacheConfig(num_gpu_blocks=64),
            scheduler_config=SchedulerConfig(
                max_num_seqs=32, max_num_batched_tokens=256, async_scheduling=False
            ),
            compilation_config=CompilationConfig(
                use_cudagraph=(moe_backend != 'deep_gemm'), cudagraph_capture_sizes=(16,)
            ),
            kernel_config=KernelConfig(
                moe_backend=moe_backend,
                marlin_5090_tuned=True,
                fuse_mhc_fp8=opt,
            ),
        )
        worker = GPUWorker(cfg, local_rank=0, distributed=False, layer_indices=[0, 2, 3])
        worker.load_model()
        worker.initialize_cache(256)
        worker.capture_model(sizes=(16,))
        runner = worker.model_runner
        assert runner is not None

        out_toks = run_greedy_decode(worker, B)
        out_h = runner.last_hidden(B).clone()
        if moe_backend == "sm120_fp4":
            # Re-run prefill and graph decode with freshly allocated requests.
            # Compare BF16 bits, including the former unstable request #16.
            for _ in range(3):
                assert run_greedy_decode(worker, B) == out_toks
                assert torch.equal(runner.last_hidden(B).view(torch.int16), out_h.view(torch.int16))
        worker.close()
        del worker, runner
        gc.collect()
        torch.cuda.empty_cache()
        return out_toks, out_h

    dg_toks, dg_h = _run("deep_gemm", opt=False)
    sm_base_toks, sm_base_h = _run("sm120_fp4", opt=False)
    sm_opt_toks, sm_opt_h = _run("sm120_fp4", opt=True)

    rms_cg = (sm_base_h.float() - sm_opt_h.float()).pow(2).mean().sqrt().item()
    match_cg = sum(a == b for a, b in zip(sm_base_toks, sm_opt_toks))
    rms_dg = (dg_h.float() - sm_opt_h.float()).pow(2).mean().sqrt().item()
    match_dg = sum(a == b for a, b in zip(dg_toks, sm_opt_toks))
    print(
        f"[CHECK] E2E 3-layer [0,2,3] SM120-FP4+mHC-FP8 (B=16 CUDA Graph): "
        f"vs_base={match_cg}/{B} (rms={rms_cg:.6f}), vs_DeepGEMM={match_dg}/{B} (rms={rms_dg:.6f})"
    )
    mismatches = [
        (i, base, opt)
        for i, (base, opt) in enumerate(zip(sm_base_toks, sm_opt_toks), start=1)
        if base != opt
    ]
    assert match_cg == B and rms_cg < 5e-3, (
        f"SM120 base vs optimized: {match_cg}/{B}, rms={rms_cg}, "
        f"mismatches (request, base, optimized)={mismatches}"
    )
    assert rms_dg < 1.5e-2, f"Hidden RMS vs DeepGEMM too large: {rms_dg}"


if __name__ == "__main__":
    assert "vllm" not in sys.modules
    torch.cuda.set_device(0)
    init_single_gpu_parallel()
    try:
        test_captured_scratch_survives_eager_growth()
        test_layer3_ep8_roofline_and_parity()
        test_e2e_3layer_cudagraph_parity()
    finally:
        destroy_model_parallel()
    assert "vllm" not in sys.modules
    print("ALL STAGE 3 SM120-FP4 VERIFICATIONS PASSED!")

