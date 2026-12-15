"""W4A16 MXFP4 Marlin expert backend mirroring `vllm/.../fused_moe/experts/marlin_moe.py`."""

from __future__ import annotations

import torch

from .....kernels.dispatch import align_local
from .....kernels.native import native_ops
from ..config import FusedMoEConfig
from .base import FusedMoEExperts

# Exponent=2, mantissa=1, signed, finite-only, no NaN (matches csrc/core/scalar_type.hpp).
_MXFP4_SCALAR_TYPE = 2 | (1 << 8) | (1 << 16) | (1 << 49)


def _pack_marlin_mxfp4(
    matrix: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n, half_k = matrix.shape
    perm = torch.empty(0, dtype=torch.int32, device=matrix.device)
    packed = native_ops().gptq_marlin_repack(
        matrix.view(torch.int32).T.contiguous(), perm, half_k * 2, n, 4, False
    )
    byte = scales.view(torch.uint8).T.contiguous()
    perm64 = [i + 8 * j for i in range(8) for j in range(8)]
    byte = byte.reshape(-1, 64)[:, perm64].reshape(-1, 4)[:, [0, 2, 1, 3]]
    return packed, byte.reshape(-1, n).contiguous().view(torch.float8_e8m0fnu)


class MarlinMxfp4Experts(FusedMoEExperts):
    """W4A16 MXFP4 Marlin grouped GEMM backend (zero BLOCK_M=128 padding waste in decode)."""

    def __init__(self, moe_config: FusedMoEConfig, device: torch.device) -> None:
        super().__init__(moe_config, device)
        self.workspace = torch.zeros(
            torch.cuda.get_device_properties(device).multi_processor_count * 4,
            dtype=torch.int32,
            device=device,
        )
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
        w13s, w2s, s13s, s2s = [], [], [], []
        for w1, w3, w2, s1, s3, s2 in zip(
            w1_list, w3_list, w2_list, s1_list, s3_list, s2_list
        ):
            pw13, ps13 = _pack_marlin_mxfp4(torch.cat((w1, w3), dim=0), torch.cat((s1, s3), dim=0))
            pw2, ps2 = _pack_marlin_mxfp4(w2, s2)
            w13s.append(pw13)
            w2s.append(pw2)
            s13s.append(ps13)
            s2s.append(ps2)
        self.w13 = torch.stack(w13s)
        self.w2 = torch.stack(w2s)
        self.s13 = torch.stack(s13s)
        self.s2 = torch.stack(s2s)

    @staticmethod
    def _select_5090_config(
        m: int, num_experts: int, top_k: int, *, tuned: bool
    ) -> tuple[int, int, int, int]:
        """Select `(tile, thread_k, thread_n, blocks_per_sm)` tuned for RTX 5090 (170 SMs)."""
        tok_per_exp = (m * top_k) / num_experts
        if not tuned:
            tile = next((t for t in (8, 16, 32, 48) if tok_per_exp < t * 0.9), 64)
            return tile, -1, -1, -1
        # Empirically swept on RTX 5090 Layer-3 32-expert EP8 slice (bit-exact <= 1e-4):
        if tok_per_exp <= 0.5:
            # Low-batch decode (M=1..20): higher SM occupancy across 170 SMs (+5.0%..+6.1%)
            return 16, 64, 128, 2
        if tok_per_exp <= 4.0:
            # Mid-low decode (M=24..168): tile=8 auto heuristic already saturates bandwidth
            return 8, -1, -1, -1
        if tok_per_exp <= 16.0:
            # High-concurrency decode (M=170..680): 2 blocks/SM hides memory latency (+0.9%)
            return 16, 64, 128, 2
        if tok_per_exp <= 32.0:
            # Ridge-point regime (M=681..1365): wider N=256 tile (+3.2%)
            return 32, 64, 256, 1
        # Prefill (M >= 1366): tile=16 eliminates 32-expert tail waste on 170 SMs (+4.9%)
        return 16, -1, -1, -1

    def _marlin_gemm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        alignment: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        gates: torch.Tensor,
        block_size: int,
        topk: int,
        weighted: bool,
        n: int,
        *,
        thread_k: int = -1,
        thread_n: int = -1,
        blocks_per_sm: int = -1,
    ) -> torch.Tensor:
        ids, experts, padded = alignment
        return native_ops().moe_wna16_marlin_gemm(
            x,
            None,
            weight,
            None,
            scale,
            None,
            None,
            None,
            None,
            None,
            self.workspace,
            ids,
            experts,
            padded,
            gates,
            block_size,
            topk,
            weighted,
            _MXFP4_SCALAR_TYPE,
            x.size(0),
            n,
            x.size(1),
            True,
            False,
            True,
            False,
            thread_k,
            thread_n,
            blocks_per_sm,
        )

    def apply(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        assert self.w13 is not None and self.w2 is not None
        assert self.s13 is not None and self.s2 is not None
        if not len(x):
            return torch.empty_like(x)
        cfg = self.moe_config
        k = topk_ids.size(1)
        tile, thread_k, thread_n, blocks_per_sm = self._select_5090_config(
            len(x), cfg.num_experts, k, tuned=cfg.marlin_5090_tuned
        )
        alignment = align_local(
            topk_ids, tile, cfg.first_local_expert, cfg.num_local_experts
        )
        width = self.w2.size(1) * 16
        gate_up = self._marlin_gemm(
            x,
            self.w13,
            self.s13,
            alignment,
            topk_weights,
            tile,
            k,
            False,
            2 * width,
            thread_k=thread_k,
            thread_n=thread_n,
            blocks_per_sm=blocks_per_sm,
        )
        activation = x.new_empty((len(x) * k, width))
        native_ops().silu_and_mul_with_clamp(
            activation, gate_up, cfg.swiglu_limit, 1.0, 0.0
        )
        products = self._marlin_gemm(
            activation,
            self.w2,
            self.s2,
            alignment,
            topk_weights,
            tile,
            1,
            True,
            x.size(1),
            thread_k=thread_k,
            thread_n=thread_n,
            blocks_per_sm=blocks_per_sm,
        ).view(len(x), k, -1)
        output = torch.empty_like(x)
        native_ops().moe_sum(products, output, topk_ids, self.ownership)
        return output
