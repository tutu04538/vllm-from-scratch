"""Phase 1 single-GPU verification (isolated from upstream vLLM).

Verifies on real DeepSeek-V4-Flash-0731 weights (Layers 0, 2, 3):
1. Full `DeepseekV4ForCausalLM` prefill + decode forward pass (SWA + C4 + C128 + MXFP4 MoE).
2. `mhc_backend`: `triton` vs `tilelang` parity.
3. `compress_backend`: `triton` vs `cute` (CuTe DSL) parity on C4 & C128.
4. `FusedMoE` expert backend parity: `MarlinMxfp4Experts` vs `DeepGemmMxfp4Experts` (contiguous & masked).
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
from dsv4_vllm.model_executor.models.deepseek_v4 import (
    AttentionMetadata,
    DeepseekV4ForCausalLM,
)
from dsv4_vllm.v1.kv_cache_interface import C4_STATE_BLOCK_SIZE, C128_STATE_BLOCK_SIZE, FULL_HISTORY_BLOCK_SIZE, SWA_BLOCK_SIZE
from dsv4_vllm.model_executor.models.deepseek_v4.weight_loader import (
    load_layer_weights,
    load_weight_map,
)

MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")


def _make_single_seq_meta(
    positions: torch.Tensor, max_len: int, device: torch.device
) -> AttentionMetadata:
    n = len(positions)
    num_swa = max(1, (max_len + SWA_BLOCK_SIZE - 1) // SWA_BLOCK_SIZE)
    num_hist = max(1, (max_len + FULL_HISTORY_BLOCK_SIZE - 1) // FULL_HISTORY_BLOCK_SIZE)
    num_c4 = max(1, (max_len + C4_STATE_BLOCK_SIZE - 1) // C4_STATE_BLOCK_SIZE)
    num_c128 = max(1, (max_len + C128_STATE_BLOCK_SIZE - 1) // C128_STATE_BLOCK_SIZE)
    b = 1
    swa_lo = torch.arange(b, b + num_swa, device=device, dtype=torch.int32).unsqueeze(0).expand(n, -1); b += num_swa
    swa_hi = torch.arange(b, b + num_swa, device=device, dtype=torch.int32).unsqueeze(0).expand(n, -1); b += num_swa
    hist = torch.arange(b, b + num_hist, device=device, dtype=torch.int32).unsqueeze(0).expand(n, -1); b += num_hist
    c4_state = torch.arange(b, b + num_c4, device=device, dtype=torch.int32).unsqueeze(0).expand(n, -1); b += num_c4
    c128_state = torch.arange(b, b + num_c128, device=device, dtype=torch.int32).unsqueeze(0).expand(n, -1)
    valid = torch.ones(n, device=device, dtype=torch.bool)
    scratch = torch.empty((n, 512), device=device, dtype=torch.float32)
    return AttentionMetadata(
        positions=positions,
        group_tables=(swa_lo, swa_hi, hist, c4_state, c128_state),
        valid_mask=valid,
        max_len=max_len,
        long_index=False,
        compress_scratch=scratch,
    )


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.float() - b.float()).pow(2).mean().sqrt().item()
    ref = b.float().pow(2).mean().sqrt().clamp_min(1e-8).item()
    return diff / ref


@torch.inference_mode()
def test_three_layer_forward_and_backend_parity() -> None:
    device = torch.device("cuda:0")
    init_single_gpu_parallel(0)
    try:
        # 1) Baseline: Triton mHC + Triton compress + Marlin MoE on Layers [0, 2, 3]
        cfg_triton = VllmConfig.from_model_path(
            MODEL_DIR,
            max_model_len=1024,
            tensor_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            sequence_parallel=False,
            moe_backend="marlin",
            mhc_backend="triton",
            compress_backend="triton",
            max_num_seqs=4,
            max_num_batched_tokens=64,
        )
        m_triton = DeepseekV4ForCausalLM(cfg_triton, device, layer_indices=[0, 2, 3])
        m_triton.load_weights()
        m_triton.allocate_kv_caches(num_blocks=600, max_batch_tokens=64)

        prefill_ids = torch.tensor(
            [0, 1280, 4210, 991, 33310, 1024, 55, 777, 888, 999, 12, 34, 56, 78, 90, 111],
            device=device,
            dtype=torch.long,
        )
        prefill_pos = torch.arange(len(prefill_ids), device=device, dtype=torch.long)
        meta_p = _make_single_seq_meta(prefill_pos, 1024, device)
        h_triton_p = m_triton.forward(prefill_ids, meta_p)
        tok0 = m_triton.lm_head.greedy(h_triton_p[-1:])
        logits0 = m_triton.compute_logits(h_triton_p[-1:])
        assert torch.isfinite(h_triton_p).all()
        assert int(tok0.item()) == int(logits0.argmax(dim=-1).item())

        # Decode step 1
        meta_d1 = _make_single_seq_meta(
            torch.tensor([len(prefill_ids)], device=device, dtype=torch.long), 1024, device
        )
        h_triton_d1 = m_triton.forward(tok0, meta_d1)
        tok1 = m_triton.lm_head.greedy(h_triton_d1)
        assert torch.isfinite(h_triton_d1).all()
        print(f"[PASS] Triton+Marlin 3-layer prefill+decode: tok0={tok0.item()} tok1={tok1.item()}")

        # Free before loading second backend combo (256 experts x 3 layers on 1 GPU)
        del m_triton
        torch.cuda.empty_cache()

        # 2) TileLang mHC + CuTe DSL compress + Marlin MoE parity
        cfg_cute = VllmConfig.from_model_path(
            MODEL_DIR,
            max_model_len=1024,
            tensor_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            sequence_parallel=False,
            moe_backend="marlin",
            mhc_backend="tilelang",
            compress_backend="cute",
            max_num_seqs=4,
            max_num_batched_tokens=64,
        )
        m_cute = DeepseekV4ForCausalLM(cfg_cute, device, layer_indices=[0, 2, 3])
        m_cute.load_weights()
        m_cute.allocate_kv_caches(num_blocks=600, max_batch_tokens=64)
        h_cute_p = m_cute.forward(prefill_ids, meta_p)
        tok0_cute = m_cute.lm_head.greedy(h_cute_p[-1:])
        h_cute_d1 = m_cute.forward(tok0_cute, meta_d1)
        tok1_cute = m_cute.lm_head.greedy(h_cute_d1)

        rms_p = _rel_rms(h_cute_p, h_triton_p)
        rms_d1 = _rel_rms(h_cute_d1, h_triton_d1)
        print(
            f"[PASS] TileLang+CuTe vs Triton parity: prefill_rms={rms_p:.6f} "
            f"decode1_rms={rms_d1:.6f} tok0=({tok0.item()},{tok0_cute.item()}) "
            f"tok1=({tok1.item()},{tok1_cute.item()})"
        )
        assert rms_p < 2e-2 and rms_d1 < 2e-2
        assert int(tok0_cute.item()) == int(tok0.item())
        assert int(tok1_cute.item()) == int(tok1.item())
        del m_cute
        torch.cuda.empty_cache()

        # 3) MoE backend parity on Layer 3 EP8 32-expert slice:
        #    Marlin W4A16 vs DeepGEMM W4A8 contiguous vs DeepGEMM W4A8 masked
        index = load_weight_map(MODEL_DIR)
        mc = cfg_triton.model_config
        tensors, _, _ = load_layer_weights(
            MODEL_DIR, 3, mc.n_routed_experts, device, weight_map=index
        )
        # Keep only first 32 experts (exact EP8 per-GPU expert count)
        e_local = 32
        w1s = [tensors[f"ffn.experts.{e}.w1.weight"] for e in range(e_local)]
        w3s = [tensors[f"ffn.experts.{e}.w3.weight"] for e in range(e_local)]
        w2s = [tensors[f"ffn.experts.{e}.w2.weight"] for e in range(e_local)]
        s1s = [tensors[f"ffn.experts.{e}.w1.scale"] for e in range(e_local)]
        s3s = [tensors[f"ffn.experts.{e}.w3.scale"] for e in range(e_local)]
        s2s = [tensors[f"ffn.experts.{e}.w2.scale"] for e in range(e_local)]

        p_cfg = FusedMoEParallelConfig(1, 1, 8, 0, False, "bf16")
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
            parallel_config=p_cfg,
        )
        marlin_exp = MarlinMxfp4Experts(moe_cfg, device)
        marlin_exp.load_local_experts(w1s, w3s, w2s, s1s, s3s, s2s)

        dg_contig = DeepGemmMxfp4Experts(moe_cfg, device, dispatch_mode="contiguous")
        dg_contig.load_local_experts(w1s, w3s, w2s, s1s, s3s, s2s)

        dg_masked = DeepGemmMxfp4Experts(moe_cfg, device, dispatch_mode="masked")
        dg_masked.w13, dg_masked.w2 = dg_contig.w13, dg_contig.w2
        dg_masked.s13, dg_masked.s2 = dg_contig.s13, dg_contig.s2

        torch.manual_seed(42)
        for m in (8, 64, 256):
            x = torch.randn((m, mc.hidden_size), device=device, dtype=torch.bfloat16) * 0.25
            # Route tokens across all 256 experts (so ~1/8 hit local experts 0..31, realistic EP8!)
            topk_ids = torch.randint(0, 256, (m, mc.num_experts_per_tok), device=device, dtype=torch.int32)
            topk_w = torch.rand((m, mc.num_experts_per_tok), device=device, dtype=torch.float32)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

            out_m = marlin_exp.apply(x, topk_w, topk_ids)
            out_dc = dg_contig.apply(x, topk_w, topk_ids)
            out_dm = dg_masked.apply(x, topk_w, topk_ids)

            rms_mc = _rel_rms(out_dc, out_m)
            rms_mm = _rel_rms(out_dm, out_m)
            rms_cm = _rel_rms(out_dc, out_dm)
            print(
                f"[PASS] MoE parity M={m:3d}: dg_contig_vs_marlin={rms_mc:.4f} "
                f"dg_masked_vs_marlin={rms_mm:.4f} contig_vs_masked={rms_cm:.5f}"
            )
            # FP8 activation quantization vs BF16 Marlin differs by ~1-2% rel RMS;
            # contiguous vs masked FP8xFP4 should be near-identical!
            assert rms_mc < 0.05 and rms_mm < 0.05 and rms_cm < 0.01
    finally:
        destroy_distributed_environment()


if __name__ == "__main__":
    test_three_layer_forward_and_backend_parity()
    print("ALL PHASE 1 SINGLE-GPU VERIFICATIONS PASSED!")
