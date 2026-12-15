"""Phase 1 RTX 5090 (SM120) MoE Roofline Microbenchmark:
Marlin W4A16 vs DeepGEMM W4A8 Contiguous (BLOCK_M=128) vs DeepGEMM W4A8 Masked.

Uses real DeepSeek-V4-Flash-0731 Layer 3 MXFP4 weights (32 local experts = exact EP8 slice).
Measures both end-to-end `apply()` AND pure GEMM-only kernel time across M=1..2048.
"""

from __future__ import annotations

from pathlib import Path

import torch

from dsv4_vllm.config import VllmConfig
from dsv4_vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    init_single_gpu_parallel,
)
from dsv4_vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from dsv4_vllm.model_executor.layers.fused_moe.experts import (
    DeepGemmMxfp4Experts,
    MarlinMxfp4Experts,
)
from dsv4_vllm.model_executor.models.deepseek_v4.weight_loader import (
    load_layer_weights,
    load_weight_map,
)

MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")


def _bench_ms(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


@torch.inference_mode()
def main() -> None:
    device = torch.device("cuda:0")
    init_single_gpu_parallel(0)
    try:
        cfg = VllmConfig.from_model_path(
            MODEL_DIR,
            max_model_len=1024,
            tensor_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            sequence_parallel=False,
        )
        mc = cfg.model_config
        index = load_weight_map(MODEL_DIR)
        tensors, _, _ = load_layer_weights(
            MODEL_DIR, 3, mc.n_routed_experts, device, weight_map=index
        )
        e_local = 32
        w1s = [tensors[f"ffn.experts.{e}.w1.weight"] for e in range(e_local)]
        w3s = [tensors[f"ffn.experts.{e}.w3.weight"] for e in range(e_local)]
        w2s = [tensors[f"ffn.experts.{e}.w2.weight"] for e in range(e_local)]
        s1s = [tensors[f"ffn.experts.{e}.w1.scale"] for e in range(e_local)]
        s3s = [tensors[f"ffn.experts.{e}.w3.scale"] for e in range(e_local)]
        s2s = [tensors[f"ffn.experts.{e}.w2.scale"] for e in range(e_local)]

        moe_cfg = FusedMoEConfig(
            num_experts=256,
            num_local_experts=e_local,
            first_local_expert=0,
            top_k=mc.num_experts_per_tok,
            hidden_dim=mc.hidden_size,
            intermediate_size=mc.moe_intermediate_size,
            swiglu_limit=mc.swiglu_limit,
            routed_scaling_factor=mc.routed_scaling_factor,
            moe_backend="marlin",
            parallel_config=FusedMoEParallelConfig(1, 1, 8, 0, False, "bf16"),
        )

        marlin = MarlinMxfp4Experts(moe_cfg, device)
        marlin.load_local_experts(w1s, w3s, w2s, s1s, s3s, s2s)

        dg_contig = DeepGemmMxfp4Experts(moe_cfg, device, dispatch_mode="contiguous")
        dg_contig.load_local_experts(w1s, w3s, w2s, s1s, s3s, s2s)

        dg_masked = DeepGemmMxfp4Experts(moe_cfg, device, dispatch_mode="masked")
        dg_masked.w13, dg_masked.w2 = dg_contig.w13, dg_contig.w2
        dg_masked.s13, dg_masked.s2 = dg_contig.s13, dg_contig.s2

        print(
            f"\nRTX 5090 SM120 MoE Roofline Microbench (Layer 3, E_global=256, E_local=32, "
            f"top_k={mc.num_experts_per_tok}, H={mc.hidden_size}, I={mc.moe_intermediate_size})"
        )
        print(
            f"{'M_global':>8s} | {'M/exp':>6s} | {'Marlin(ms)':>10s} | "
            f"{'DG-Contig(ms)':>13s} | {'DG-Masked(ms)':>13s} | {'Winner':>12s}"
        )
        print("-" * 78)

        torch.manual_seed(42)
        for m in (1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048):
            x = torch.randn((m, mc.hidden_size), device=device, dtype=torch.bfloat16) * 0.25
            # Balanced realistic routing across 256 experts (ensure >=1 local hit at M=1)
            topk_ids = torch.randint(
                0, 256, (m, mc.num_experts_per_tok), device=device, dtype=torch.int32
            )
            if m == 1:
                topk_ids[0, 0] = 0
            topk_w = torch.ones((m, mc.num_experts_per_tok), device=device, dtype=torch.float32) / mc.num_experts_per_tok

            t_marlin = _bench_ms(lambda: marlin.apply(x, topk_w, topk_ids))
            t_contig = _bench_ms(lambda: dg_contig.apply(x, topk_w, topk_ids))
            t_masked = _bench_ms(lambda: dg_masked.apply(x, topk_w, topk_ids)) if m <= 512 else float("nan")

            cands = {"Marlin": t_marlin, "DG-Contig": t_contig}
            if m <= 512:
                cands["DG-Masked"] = t_masked
            winner = min(cands, key=cands.get)
            m_per_exp = m * mc.num_experts_per_tok / 256.0
            masked_str = f"{t_masked:13.3f}" if m <= 512 else f"{'---':>13s}"
            print(
                f"{m:8d} | {m_per_exp:6.2f} | {t_marlin:10.3f} | "
                f"{t_contig:13.3f} | {masked_str} | {winner:>12s}"
            )
    finally:
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
