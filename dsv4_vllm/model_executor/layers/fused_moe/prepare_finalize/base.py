"""FusedMoEPrepareAndFinalize ABC mirroring `vllm/model_executor/layers/fused_moe/modular_kernel.py`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class PrepareResult:
    """Dispatched local inputs for `FusedMoEExperts` plus opaque combine context."""

    hidden_states: torch.Tensor | None
    fp8_input: tuple[torch.Tensor, torch.Tensor] | None
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    out_dtype: torch.dtype
    combine_ctx: Any = None
    precomputed_total_padded: int | None = None
    precomputed_local_pairs: int | None = None


class FusedMoEPrepareAndFinalize(ABC):
    """Orthogonal EP dispatch/combine interface decoupled from `FusedMoEExperts`."""

    @abstractmethod
    def prepare(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        group_ep_all_gather: bool = False,
    ) -> PrepareResult:
        """Quantize (if applicable) and dispatch tokens across EP ranks."""

    @abstractmethod
    def finalize(
        self,
        local_out: torch.Tensor,
        combine_ctx: Any,
    ) -> torch.Tensor:
        """Combine expert outputs across EP ranks back to local token shards."""
