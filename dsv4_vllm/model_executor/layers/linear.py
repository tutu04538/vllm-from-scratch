"""Block-quantized FP8 linear layers using DeepGEMM SM120 kernels.

Mirrors `vllm/model_executor/layers/linear.py` + `quantization/fp8.py`
(`ReplicatedLinear`, `ColumnParallelLinear`, `RowParallelLinear`, and grouped
`fp8_einsum` for DeepSeek-V4's `wo_a`).
"""

from __future__ import annotations

import deep_gemm
import torch
import torch.nn as nn

from ...distributed.parallel_state import get_tp_group
from ...kernels.fp8 import activate, weight_layout


class FP8BlockLinear(nn.Module):
    """DeepGEMM 128x128 block-quantized FP8 linear projection."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        reduce_results: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.reduce_results = reduce_results
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), device=device, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(
            torch.empty((out_features // 128, in_features // 128), device=device, dtype=torch.float8_e8m0fnu),
            requires_grad=False,
        )
        self._dg_weight: tuple[torch.Tensor, torch.Tensor] | None = None

    def load_fp8_weight(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale = nn.Parameter(scale, requires_grad=False)
        self._dg_weight = weight_layout(self.weight, self.weight_scale)

    def forward(
        self,
        x: torch.Tensor,
        *,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        partial_output: bool = False,
    ) -> torch.Tensor:
        if self._dg_weight is None:
            self._dg_weight = weight_layout(self.weight, self.weight_scale)
        w, sf = self._dg_weight
        act = activate(x) if fp8_input is None else fp8_input
        out_dtype = torch.bfloat16 if x.dtype == torch.float8_e4m3fn else x.dtype
        out = torch.empty((x.shape[0], w.shape[0]), dtype=out_dtype, device=x.device)
        deep_gemm.fp8_gemm_nt(act, (w, sf), out, disable_ue8m0_cast=False)
        if self.reduce_results and not partial_output:
            out = get_tp_group().all_reduce(out)
        return out


class FP8GroupedEinsum(nn.Module):
    """Grouped FP8 einsum `bhr,hdr->bhd` for DeepSeek-V4 `attn.wo_a`."""

    def __init__(self, num_groups: int) -> None:
        super().__init__()
        self.num_groups = num_groups
        self._dg_weight: tuple[torch.Tensor, torch.Tensor] | None = None

    def load_fp8_weight(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        self._dg_weight = weight_layout(weight, scale, groups=self.num_groups)

    def forward(
        self,
        fp8_and_scales: tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor,
    ) -> torch.Tensor:
        assert self._dg_weight is not None, "FP8GroupedEinsum weights not loaded"
        deep_gemm.fp8_einsum(
            "bhr,hdr->bhd", fp8_and_scales, self._dg_weight, out, recipe=(1, 1, 128)
        )
        return out
