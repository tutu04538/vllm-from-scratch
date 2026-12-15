"""SM120 FP8xFP4 DeepGEMM expert backend mirroring `vllm/.../experts/deep_gemm_moe.py`.

Uses ONE native MXFP4 (UE8M0 scale) weight layout to support BOTH:
1. `contiguous` grouped GEMM (`m_grouped_fp8_fp4_gemm_nt_contiguous`, BLOCK_M=128) —
   optimal for Compute-Bound prefill (M_per_expert >= 24).
2. `masked` grouped GEMM (`m_grouped_fp8_fp4_gemm_nt_masked`, expected_m <= 16) —
   allows direct head-to-head decode benchmarking on SM120 against Marlin W4A16
   with zero extra weight memory!
"""

from __future__ import annotations

import deep_gemm
import torch

from .....kernels.fp8 import activate
from .....kernels.native import native_ops
from ..config import FusedMoEConfig
from .base import FusedMoEExperts


def _activate_3d_masked(x_3d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [E, M, K] BF16 -> FP8 + column-major UE8M0 scales matching DeepGEMM masked stride."""
    e, m, k = x_3d.shape
    assert m % 4 == 0
    sf_cols = (k // 128 + 3) // 4
    q_3d = torch.empty_like(x_3d, dtype=torch.float8_e4m3fn)
    # stride(-2)==1, stride(-1)==m, stride(-3)==m*sf_cols == stride(-1)*size(-1)
    sf_3d = torch.empty_strided(
        (e, m, sf_cols),
        (m * sf_cols, 1, m),
        device=x_3d.device,
        dtype=torch.int32,
    )
    for g in range(e):
        native_ops().per_token_group_fp8_quant_packed(
            x_3d[g], q_3d[g], sf_3d[g], 128, 1e-10, -448.0, 448.0
        )
    return q_3d, sf_3d


def _pack_deepgemm_mxfp4_sf(
    scales: torch.Tensor, mn: int, k: int, num_groups: int
) -> torch.Tensor:
    sf_fp32 = scales.view(torch.float8_e8m0fnu).float()
    return deep_gemm.transform_sf_into_required_layout(
        sf=sf_fp32,
        mn=mn,
        k=k,
        recipe=(1, 1, 32),
        num_groups=num_groups,
        is_sfa=False,
    )


class DeepGemmMxfp4Experts(FusedMoEExperts):
    """SM120 W4A8 (FP8 activation x MXFP4 weight) DeepGEMM MoE experts."""

    _ACT_BLOCK_K = 128
    _WEIGHT_BLOCK_K = 32

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        device: torch.device,
        *,
        dispatch_mode: str = "contiguous",
    ) -> None:
        super().__init__(moe_config, device)
        if dispatch_mode not in ("contiguous", "masked", "auto"):
            raise ValueError(f"Unsupported dispatch_mode: {dispatch_mode!r}")
        self.dispatch_mode = dispatch_mode
        self.w13: torch.Tensor | None = None
        self.w2: torch.Tensor | None = None
        self.s13: torch.Tensor | None = None
        self.s2: torch.Tensor | None = None

    def load_local_experts(
        self,
        w1_list: list[torch.Tensor],
        w3_list: list[torch.Tensor],
        w2_list: list[torch.Tensor],
        s1_list: list[torch.Tensor],
        s3_list: list[torch.Tensor],
        s2_list: list[torch.Tensor],
    ) -> None:
        # DeepGEMM 2.6.1 expects FP4-packed weights viewed as int8: [E, N, K//2]
        w13 = torch.stack(
            [torch.cat((w1, w3), dim=0) for w1, w3 in zip(w1_list, w3_list)], dim=0
        ).contiguous()
        s13_raw = torch.stack(
            [torch.cat((s1, s3), dim=0) for s1, s3 in zip(s1_list, s3_list)], dim=0
        ).contiguous()
        w2 = torch.stack(w2_list, dim=0).contiguous()
        s2_raw = torch.stack(s2_list, dim=0).contiguous()

        e, n13, half_k13 = w13.shape
        _, n2, half_k2 = w2.shape
        self.w13 = w13.view(torch.int8)
        self.w2 = w2.view(torch.int8)
        self.s13 = _pack_deepgemm_mxfp4_sf(s13_raw, n13, half_k13 * 2, e)
        self.s2 = _pack_deepgemm_mxfp4_sf(s2_raw, n2, half_k2 * 2, e)

    def _apply_contiguous(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        assert self.w13 is not None and self.w2 is not None
        assert self.s13 is not None and self.s2 is not None
        cfg = self.moe_config
        num_tokens, hidden = x.shape
        top_k = topk_ids.size(1)
        align = deep_gemm.get_mk_alignment_for_contiguous_layout()

        # Map global expert IDs to local [0..E_local-1] (remote experts -> -1)
        local_eids = self.ownership[topk_ids.long()].reshape(-1)
        valid_mask = local_eids >= 0
        if not valid_mask.any():
            return torch.zeros_like(x)

        flat_tok = (
            torch.arange(num_tokens, device=x.device, dtype=torch.long)
            .unsqueeze(1)
            .expand(num_tokens, top_k)
            .reshape(-1)
        )
        flat_w = topk_weights.reshape(-1)

        v_eids = local_eids[valid_mask]
        v_toks = flat_tok[valid_mask]
        v_wts = flat_w[valid_mask]

        # Sort assignments by local expert ID and pad each active expert to `align` (128).
        order = torch.argsort(v_eids, stable=True)
        v_eids = v_eids[order]
        v_toks = v_toks[order]
        v_wts = v_wts[order]

        counts = torch.bincount(v_eids.long(), minlength=cfg.num_local_experts)
        padded_counts = ((counts + align - 1) // align) * align
        m_sum = int(padded_counts.sum().item())
        if m_sum == 0:
            return torch.zeros_like(x)

        # Compute write offsets inside the padded contiguous buffer [m_sum, K]
        expert_starts = torch.cumsum(padded_counts, dim=0) - padded_counts
        raw_starts = torch.cumsum(counts, dim=0) - counts
        intra_idx = torch.arange(v_eids.numel(), device=x.device, dtype=torch.long) - raw_starts[v_eids.long()]
        dst_rows = expert_starts[v_eids.long()] + intra_idx

        # Build grouped_layout [m_sum] with local expert ID per row (-1 for padding)
        grouped_layout = torch.full((m_sum,), -1, device=x.device, dtype=torch.int32)
        grouped_layout[dst_rows] = v_eids.to(torch.int32)
        # DeepGEMM contiguous layout requires entire align-blocks belonging to an
        # active expert to carry that expert's ID (not -1 inside its padded tail).
        active_experts = torch.nonzero(padded_counts > 0, as_tuple=False).flatten()
        for e_id in active_experts.tolist():
            s = int(expert_starts[e_id].item())
            p = int(padded_counts[e_id].item())
            grouped_layout[s : s + p] = e_id

        # Gather & FP8-quantize activations into padded contiguous buffer
        x_padded = torch.zeros((m_sum, hidden), device=x.device, dtype=x.dtype)
        x_padded[dst_rows] = x[v_toks]
        a1q, a1q_sf = activate(x_padded)

        n13 = self.w13.size(1)
        mm1_out = torch.empty((m_sum, n13), device=x.device, dtype=x.dtype)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (a1q, a1q_sf),
            (self.w13, self.s13),
            mm1_out,
            grouped_layout,
            recipe_a=(1, self._ACT_BLOCK_K),
            recipe_b=(1, self._WEIGHT_BLOCK_K),
        )

        inter = n13 // 2
        act_out = torch.empty((m_sum, inter), device=x.device, dtype=x.dtype)
        native_ops().silu_and_mul_with_clamp(
            act_out, mm1_out, cfg.swiglu_limit, 1.0, 0.0
        )
        a2q, a2q_sf = activate(act_out)

        mm2_out = torch.empty((m_sum, hidden), device=x.device, dtype=x.dtype)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (a2q, a2q_sf),
            (self.w2, self.s2),
            mm2_out,
            grouped_layout,
            recipe_a=(1, self._ACT_BLOCK_K),
            recipe_b=(1, self._WEIGHT_BLOCK_K),
        )

        # Scatter-add weighted expert outputs back to [num_tokens, hidden]
        out_fp32 = torch.zeros((num_tokens, hidden), device=x.device, dtype=torch.float32)
        weighted = mm2_out[dst_rows].float() * v_wts.unsqueeze(-1)
        out_fp32.index_add_(0, v_toks, weighted)
        return out_fp32.to(x.dtype)

    def _apply_masked(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Low-M masked grouped GEMM using the exact same MXFP4 weights as contiguous."""
        assert self.w13 is not None and self.w2 is not None
        assert self.s13 is not None and self.s2 is not None
        cfg = self.moe_config
        num_tokens, hidden = x.shape
        top_k = topk_ids.size(1)
        e_local = cfg.num_local_experts

        local_eids = self.ownership[topk_ids.long()].reshape(-1)
        valid_mask = local_eids >= 0
        if not valid_mask.any():
            return torch.zeros_like(x)

        flat_tok = (
            torch.arange(num_tokens, device=x.device, dtype=torch.long)
            .unsqueeze(1)
            .expand(num_tokens, top_k)
            .reshape(-1)
        )
        flat_w = topk_weights.reshape(-1)
        v_eids = local_eids[valid_mask]
        v_toks = flat_tok[valid_mask]
        v_wts = flat_w[valid_mask]

        order = torch.argsort(v_eids, stable=True)
        v_eids = v_eids[order]
        v_toks = v_toks[order]
        v_wts = v_wts[order]

        counts = torch.bincount(v_eids.long(), minlength=e_local).to(torch.int32)
        max_m = max(128, ((int(counts.max().item()) + 127) // 128) * 128)  # >= DeepGEMM SM120 BLOCK_M
        expected_m = max(1, int((v_eids.numel() + e_local - 1) // e_local))

        raw_starts = torch.cumsum(counts.long(), dim=0) - counts.long()
        intra_idx = torch.arange(v_eids.numel(), device=x.device, dtype=torch.long) - raw_starts[v_eids.long()]

        # [E_local, max_m, K] activation buffer
        x_3d = torch.zeros((e_local, max_m, hidden), device=x.device, dtype=x.dtype)
        x_3d[v_eids.long(), intra_idx] = x[v_toks]

        a1q_3d, a1q_sf_3d = _activate_3d_masked(x_3d)

        n13 = self.w13.size(1)
        mm1_out = torch.zeros((e_local, max_m, n13), device=x.device, dtype=x.dtype)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked(
            (a1q_3d, a1q_sf_3d),
            (self.w13, self.s13),
            mm1_out,
            counts,
            expected_m,
            recipe_a=(1, self._ACT_BLOCK_K),
            recipe_b=(1, self._WEIGHT_BLOCK_K),
        )

        inter = n13 // 2
        act_2d = torch.empty((e_local * max_m, inter), device=x.device, dtype=x.dtype)
        native_ops().silu_and_mul_with_clamp(
            act_2d, mm1_out.view(-1, n13), cfg.swiglu_limit, 1.0, 0.0
        )
        a2q_3d, a2q_sf_3d = _activate_3d_masked(act_2d.view(e_local, max_m, inter))

        mm2_out = torch.empty((e_local, max_m, hidden), device=x.device, dtype=x.dtype)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_masked(
            (a2q_3d, a2q_sf_3d),
            (self.w2, self.s2),
            mm2_out,
            counts,
            expected_m,
            recipe_a=(1, self._ACT_BLOCK_K),
            recipe_b=(1, self._WEIGHT_BLOCK_K),
        )

        out_fp32 = torch.zeros((num_tokens, hidden), device=x.device, dtype=torch.float32)
        gathered = mm2_out[v_eids.long(), intra_idx].float() * v_wts.unsqueeze(-1)
        out_fp32.index_add_(0, v_toks, gathered)
        return out_fp32.to(x.dtype)

    def apply(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        if not len(x):
            return torch.empty_like(x)
        if self.dispatch_mode == "masked":
            return self._apply_masked(x, topk_weights, topk_ids)
        if self.dispatch_mode == "auto":
            m_per_expert = topk_ids.numel() / self.moe_config.num_experts
            if m_per_expert < self.moe_config.hybrid_tokens_per_expert_threshold:
                return self._apply_masked(x, topk_weights, topk_ids)
        return self._apply_contiguous(x, topk_weights, topk_ids)
