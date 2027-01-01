"""SM120 Native FP8 x MXFP4 W4A8 + Shared-Weight DeepGEMM Hybrid MoE Expert Backend.

Single-weight-copy SM120 (RTX 5090) MoE backend:
- Graph capture and sparse batches: Custom SM120 PTX 8.7 `m16n8k32` `e4m3 x e2m1` W4A8 Grouped GEMM V2
  (`TILE_K=256` full 128B cache-line loads, true overlapped double-buffered `STAGES=2`
  pipeline for 2-4 CTAs/SM occupancy, hardware `ldmatrix.m8n8.x4` for A, 4-instruction
  `PRMT+SHF+LOP3` FP4 unpack for B, single-CTA `fast_align_local`, fused SwiGLU+clamp+FP8
  quant, and ordered FP32 reduction of per-slot BF16 contributions).
- Dense eager batches: Shares the EXACT SAME raw `[E_local, N, K/2]` MXFP4 weight tensors with
  `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` via fused routing and ordered reduction kernels
  and a shared device-level pre-allocated Prefill scratch pool (zero per-layer allocs!).
- Also exposes `apply_fp8(a_q, a_sf, ...)` to accept pre-quantized FP8 activations directly
  from Phase 4A fused `mHC+FP8` and single-shot EP8 FP8+Routing `all_gather`.
"""

from __future__ import annotations

import deep_gemm
import torch

from .....kernels.fp8 import activate as fp8_activate
from .....kernels.sm120_fp4_ops import sm120_fp4_ops
from ..config import FusedMoEConfig
from .base import FusedMoEExperts


def _dg_scale_layout(scales: torch.Tensor, n: int, k: int) -> torch.Tensor:
    e = scales.size(0)
    sf_f32 = scales.view(torch.float8_e8m0fnu).float().reshape(e, n, k // 32)
    return deep_gemm.transform_sf_into_required_layout(
        sf=sf_f32, mn=n, k=k, recipe=(1, 1, 32), num_groups=e, is_sfa=False
    )


_SHARED_SCRATCH: dict[torch.device, dict] = {}
_PREFILL_SCRATCH: dict[torch.device, dict] = {}


class Sm120Mxfp4W4A8Experts(FusedMoEExperts):
    """Single-copy SM120 W4A8 (`m16n8k32` V2 Decode + pre-allocated DeepGEMM Prefill) MoE backend."""

    def __init__(self, moe_config: FusedMoEConfig, device: torch.device) -> None:
        super().__init__(moe_config, device)
        self.w13: torch.Tensor | None = None
        self.w2: torch.Tensor | None = None
        self.s13_dg: torch.Tensor | None = None
        self.s2_dg: torch.Tensor | None = None

        # Replay embeds raw pointers. Keep every captured allocation alive even
        # when a later, larger eager batch replaces the device-wide scratch.
        self._graph_scratch: dict[int, dict] = {}
        self._cap_m = 0
        self._sorted_ids: torch.Tensor | None = None
        self._expert_ids: torch.Tensor | None = None
        self._num_padded: torch.Tensor | None = None
        self._mm1_bf16: torch.Tensor | None = None
        self._act_q: torch.Tensor | None = None
        self._act_sf_buf: torch.Tensor | None = None

    def load_local_experts(
        self,
        w1_list: list[torch.Tensor],
        w3_list: list[torch.Tensor],
        w2_list: list[torch.Tensor],
        s1_list: list[torch.Tensor],
        s3_list: list[torch.Tensor],
        s2_list: list[torch.Tensor],
    ) -> None:
        w13 = torch.stack(
            [torch.cat((w1, w3), dim=0) for w1, w3 in zip(w1_list, w3_list)]
        ).contiguous()
        s13 = torch.stack(
            [torch.cat((s1, s3), dim=0) for s1, s3 in zip(s1_list, s3_list)]
        ).contiguous()
        w2 = torch.stack(w2_list).contiguous()
        s2 = torch.stack(s2_list).contiguous()

        cfg = self.moe_config
        self.w13 = w13
        self.w2 = w2
        self.s13_dg = _dg_scale_layout(s13, 2 * cfg.intermediate_size, cfg.hidden_dim)
        self.s2_dg = _dg_scale_layout(s2, cfg.hidden_dim, cfg.intermediate_size)
        # Ensure CUDA extension is compiled before CUDA Graph capture
        sm120_fp4_ops()

    def _ensure_scratch(self, m: int) -> None:
        buf = _SHARED_SCRATCH.get(self.device)
        cfg = self.moe_config
        shape = (cfg.hidden_dim, cfg.intermediate_size, cfg.top_k)
        if (buf is None or m > buf["cap_m"] or cfg.num_local_experts > buf["num_local"]
                or buf["shape"] != shape):
            cap = max(1024, ((m + 255) // 256) * 256)
            num_local = max(cfg.num_local_experts, buf["num_local"] if buf else 32)
            max_r = cap * cfg.top_k
            max_sorted = max_r + num_local * 128
            max_tiles = (max_sorted + 15) // 16
            max_sf_stride = ((max_r + 3) // 4) * 4
            buf = {
                "shape": shape,
                "cap_m": cap,
                "num_local": num_local,
                "sorted_ids": torch.empty(max_sorted, dtype=torch.int32, device=self.device),
                "expert_ids": torch.empty(max_tiles, dtype=torch.int32, device=self.device),
                "num_padded": torch.empty(1, dtype=torch.int32, device=self.device),
                "mm1_bf16": torch.empty(
                    max_r * max(2 * cfg.intermediate_size, cfg.hidden_dim),
                    dtype=torch.bfloat16, device=self.device,
                ),
                "act_q": torch.empty(
                    (max_r, cfg.intermediate_size), dtype=torch.float8_e4m3fn, device=self.device
                ),
                "act_sf_buf": torch.empty(
                    max_sf_stride * (cfg.intermediate_size // 512),
                    dtype=torch.int32,
                    device=self.device,
                ),
            }
            _SHARED_SCRATCH[self.device] = buf
        if torch.cuda.is_current_stream_capturing():
            self._graph_scratch[id(buf)] = buf
        self._sorted_ids = buf["sorted_ids"]
        self._expert_ids = buf["expert_ids"]
        self._num_padded = buf["num_padded"]
        self._mm1_bf16 = buf["mm1_bf16"]
        self._act_q = buf["act_q"]
        self._act_sf_buf = buf["act_sf_buf"]
        self._cap_m = buf["cap_m"]

    def _ensure_prefill_align(self, max_padded: int) -> dict:
        buf = _PREFILL_SCRATCH.get(self.device)
        if buf is None:
            buf = {"cap_align": 0, "cap_compute": 0, "h": 0}
            _PREFILL_SCRATCH[self.device] = buf
        if max_padded > buf["cap_align"]:
            cap = max(max_padded, 16384)
            buf["cap_align"] = cap
            buf["sorted_ids"] = torch.empty(cap, dtype=torch.int32, device=self.device)
            buf["inverse"] = torch.empty(cap, dtype=torch.int32, device=self.device)
            buf["expert_ids"] = torch.empty((cap + 127) // 128, dtype=torch.int32, device=self.device)
            buf["num_padded"] = torch.empty(1, dtype=torch.int32, device=self.device)
        return buf

    def _ensure_prefill_compute(self, total_padded: int, h: int) -> dict:
        cfg = self.moe_config
        buf = _PREFILL_SCRATCH[self.device]
        if (total_padded > buf["cap_compute"] or h != buf["h"]
                or cfg.intermediate_size != buf.get("intermediate_size")):
            # Buffer-aliased Prefill compute scratch sized to ACTUAL local `total_padded`
            # (~1/EP of global pairs, ~96-240 MB across all 43 layers even at budget=8192):
            # - mm2 reuses mm1 (dead after fused SwiGLU+FP8 quant)
            # - act_q reuses dg_q (dead after w13 GEMM)
            cap = max(total_padded, 8192)
            max_bf16_cols = max(2 * cfg.intermediate_size, h)
            max_fp8_cols = max(h, cfg.intermediate_size)
            for _k in ("fp8_buf", "sf_buf", "m_indices", "bf16_buf"):
                buf.pop(_k, None)
            buf["cap_compute"] = cap
            buf["h"] = h
            buf["intermediate_size"] = cfg.intermediate_size
            buf["fp8_buf"] = torch.empty(cap * max_fp8_cols, dtype=torch.float8_e4m3fn, device=self.device)
            buf["sf_buf"] = torch.empty(
                cap * (max_fp8_cols // 512), dtype=torch.int32, device=self.device
            )
            buf["m_indices"] = torch.empty(cap, dtype=torch.int32, device=self.device)
            buf["bf16_buf"] = torch.empty(
                cap * max_bf16_cols, dtype=torch.bfloat16, device=self.device
            )
        return buf

    def _apply_decode_sm120(
        self,
        a_q: torch.Tensor,
        a_sf: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        assert self.w13 is not None and self.w2 is not None
        assert self.s13_dg is not None and self.s2_dg is not None
        ops = sm120_fp4_ops()
        cfg = self.moe_config
        m = a_q.size(0)
        k = topk_ids.size(1)
        r = m * k

        self._ensure_scratch(m)
        assert self._sorted_ids is not None and self._expert_ids is not None
        assert self._num_padded is not None and self._mm1_bf16 is not None
        assert self._act_q is not None and self._act_sf_buf is not None

        # Empirically swept RTX 5090 (170-SM) V2 true-overlapped STAGES=2 tile schedule:
        # - M <= 16:      (16, 64)  -> 64 N-blocks, 24.5 KB SMEM, 4 CTAs/SM (~18.5 us at M=1!)
        # - 16 < M <= 64: (16, 128) -> 40.5 KB SMEM, 2 CTAs/SM (+19% at M=64!)
        # - 64 < M <= 256:(16, 64)  -> 4 CTAs/SM (+30% at M=256!)
        # - M > 256:      (16, 128) -> 2 CTAs/SM (+5-14% at M=512..1024!)
        if m <= 16:
            tile_m, tile_n = 16, 64
        elif m <= 64:
            tile_m, tile_n = 16, 128
        elif m <= 256:
            tile_m, tile_n = 16, 64
        else:
            tile_m, tile_n = 16, 128

        max_padded = min(r * tile_m, r + cfg.num_local_experts * (tile_m - 1))
        max_tiles = (max_padded + tile_m - 1) // tile_m
        sorted_ids = self._sorted_ids[:max_padded]
        expert_ids = self._expert_ids[:max_tiles]

        ops.fast_align_local(
            topk_ids,
            sorted_ids,
            expert_ids,
            self._num_padded,
            cfg.first_local_expert,
            cfg.num_local_experts,
            tile_m,
        )

        gate_width = 2 * cfg.intermediate_size
        mm1 = self._mm1_bf16[:r * gate_width].view(r, gate_width)
        ops.w4a8_moe_k256(
            a_q, a_sf, self.w13, self.s13_dg,
            sorted_ids, expert_ids, self._num_padded,
            topk_weights, mm1,
            r, k, 1, tile_m, tile_n, 1, 0, False,
        )

        act_q = self._act_q[:r]
        sf_stride = ((r + 3) // 4) * 4
        sf_cols = cfg.intermediate_size // 512
        act_sf = self._act_sf_buf[: sf_stride * sf_cols].as_strided(
            (r, sf_cols), (1, sf_stride)
        )
        ops.fused_swiglu_clamp_fp8_quant(mm1, act_q, act_sf, cfg.swiglu_limit)

        # SwiGLU has consumed mm1 on this stream. Reuse it for one weighted
        # BF16 row per original route, even when the gate and hidden widths differ.
        slots = mm1 if gate_width == cfg.hidden_dim else self._mm1_bf16[
            :r * cfg.hidden_dim
        ].view(r, cfg.hidden_dim)
        ops.w4a8_moe_k256(
            act_q, act_sf, self.w2, self.s2_dg,
            sorted_ids, expert_ids, self._num_padded,
            topk_weights, slots,
            r, 1, 1, tile_m, tile_n, 1, 0, True,
        )
        ops.ordered_local_sum(
            slots, topk_ids, out, cfg.first_local_expert, cfg.num_local_experts
        )
        return out

    def _apply_prefill_deepgemm(
        self,
        a_q: torch.Tensor,
        a_sf: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor,
        *,
        precomputed_total_padded: int | None = None,
    ) -> torch.Tensor:
        """Dense eager batches: DeepGEMM FP8xFP4 sharing raw MXFP4 weights + pre-allocated scratch."""
        assert self.w13 is not None and self.w2 is not None
        assert self.s13_dg is not None and self.s2_dg is not None
        ops = sm120_fp4_ops()
        cfg = self.moe_config
        m, h = a_q.shape
        k = topk_ids.size(1)
        r = m * k
        align = 128

        max_padded = r + cfg.num_local_experts * align
        max_tiles = (max_padded + align - 1) // align
        pbuf = self._ensure_prefill_align(max_padded)
        sorted_ids = pbuf["sorted_ids"][:max_padded]
        expert_ids = pbuf["expert_ids"][:max_tiles]
        num_padded_t = pbuf["num_padded"]
        # The aligner writes a padded GEMM row or -1 for every route.
        inverse = pbuf["inverse"][:r].view(m, k)

        ops.fast_align_local(
            topk_ids,
            sorted_ids,
            expert_ids,
            num_padded_t,
            cfg.first_local_expert,
            cfg.num_local_experts,
            align,
            inverse,
        )
        total_padded = (
            precomputed_total_padded
            if precomputed_total_padded is not None
            else int(num_padded_t.item())
        )
        if total_padded == 0:
            return out.zero_()
        pbuf = self._ensure_prefill_compute(total_padded, h)

        h_sf_cols = h // 512
        i_sf_cols = cfg.intermediate_size // 512
        dg_q = pbuf["fp8_buf"][: total_padded * h].view(total_padded, h)
        dg_sf = pbuf["sf_buf"][: total_padded * h_sf_cols].as_strided(
            (total_padded, h_sf_cols), (1, total_padded)
        )
        m_indices = pbuf["m_indices"][:total_padded]
        ops.dg_permute_fp8(
            a_q, a_sf, sorted_ids, expert_ids, dg_q, dg_sf, m_indices, total_padded, r, k
        )

        mm1 = pbuf["bf16_buf"][: total_padded * (2 * cfg.intermediate_size)].view(
            total_padded, 2 * cfg.intermediate_size
        )
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (dg_q, dg_sf), (self.w13, self.s13_dg), mm1, m_indices, recipe_a=(1, 128), recipe_b=(1, 32)
        )

        act_q = pbuf["fp8_buf"][: total_padded * cfg.intermediate_size].view(
            total_padded, cfg.intermediate_size
        )
        act_sf = pbuf["sf_buf"][: total_padded * i_sf_cols].as_strided(
            (total_padded, i_sf_cols), (1, total_padded)
        )
        ops.fused_swiglu_clamp_fp8_quant(mm1, act_q, act_sf, cfg.swiglu_limit)

        mm2 = pbuf["bf16_buf"][: total_padded * h].view(total_padded, h)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (act_q, act_sf), (self.w2, self.s2_dg), mm2, m_indices, recipe_a=(1, 128), recipe_b=(1, 32)
        )
        ops.ordered_prefill_sum(mm2, inverse, topk_weights, out)
        return out

    def _should_use_prefill_deepgemm(
        self,
        m: int,
        k: int,
        *,
        precomputed_total_padded: int | None = None,
        precomputed_local_pairs: int | None = None,
        is_capturing: bool = False,
    ) -> bool:
        """Choose by useful rows per 128-row DeepGEMM tile, not received tokens.

        See benchmarks/check_ep8.py. On EP8 Top-6, equal routing crosses near
        2048 global rows (48 pairs/expert). A concentrated router can reach the
        same fill much earlier. Graph replay always uses static M16 workspaces.
        """
        if is_capturing or m == 0:
            return False
        cfg = self.moe_config
        tuned_ep8 = (
            cfg.parallel_config.ep_size == 8 and cfg.num_experts == 256
            and k == 6 and cfg.hidden_dim == 4096 and cfg.intermediate_size == 2048
        )
        rows_per_tile = 48 if tuned_ep8 else 32
        if precomputed_local_pairs is not None and precomputed_total_padded is not None:
            return (
                precomputed_total_padded > 0
                and precomputed_local_pairs >= 512
                and precomputed_local_pairs * 128 >= rows_per_tile * precomputed_total_padded
            )
        return m * k > rows_per_tile * cfg.num_experts

    def apply_fp8(
        self,
        a_q: torch.Tensor,
        a_sf: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        precomputed_total_padded: int | None = None,
        precomputed_local_pairs: int | None = None,
    ) -> torch.Tensor:
        m = a_q.size(0)
        if m == 0:
            return torch.empty((0, a_q.size(1)), dtype=out_dtype, device=self.device)
        if precomputed_total_padded == 0:
            return torch.zeros((m, a_q.size(1)), dtype=out_dtype, device=self.device)
        if (topk_ids.ndim != 2 or topk_ids.size(0) != m or topk_ids.shape != topk_weights.shape
                or not 0 < topk_ids.size(1) <= self.moe_config.top_k):
            raise ValueError("Invalid SM120 routing shape")
        topk_ids = topk_ids.contiguous()
        topk_weights = topk_weights.contiguous()
        out = torch.empty((m, a_q.size(1)), dtype=out_dtype, device=self.device)
        if self._should_use_prefill_deepgemm(
            m,
            topk_ids.size(1),
            precomputed_total_padded=precomputed_total_padded,
            precomputed_local_pairs=precomputed_local_pairs,
            is_capturing=a_q.is_cuda and torch.cuda.is_current_stream_capturing(),
        ):
            return self._apply_prefill_deepgemm(
                a_q,
                a_sf,
                topk_weights,
                topk_ids,
                out,
                precomputed_total_padded=precomputed_total_padded,
            )
        return self._apply_decode_sm120(a_q, a_sf, topk_weights, topk_ids, out)

    def apply(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        if not len(x):
            return torch.empty_like(x)
        a_q, a_sf = fp8_activate(x)
        return self.apply_fp8(a_q, a_sf, topk_weights, topk_ids, out_dtype=x.dtype)
