"""Abstract expert execution interface mirroring `vllm/model_executor/layers/fused_moe/modular_kernel.py`."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from ..config import FusedMoEConfig


class FusedMoEExperts(nn.Module, ABC):
    """Base class for MXFP4 MoE expert backends (Marlin, DeepGEMM, future SM120 kernels)."""

    def __init__(self, moe_config: FusedMoEConfig, device: torch.device) -> None:
        super().__init__()
        self.moe_config = moe_config
        self.device = device
        # Map global expert ID -> local expert ID (-1 for remote experts)
        self.ownership = torch.full(
            (moe_config.num_experts,), -1, device=device, dtype=torch.int32
        )
        start = moe_config.first_local_expert
        end = start + moe_config.num_local_experts
        self.ownership[start:end] = torch.arange(
            moe_config.num_local_experts, device=device, dtype=torch.int32
        )

    @abstractmethod
    def load_local_experts(
        self,
        w1_list: list[torch.Tensor],
        w3_list: list[torch.Tensor],
        w2_list: list[torch.Tensor],
        s1_list: list[torch.Tensor],
        s3_list: list[torch.Tensor],
        s2_list: list[torch.Tensor],
    ) -> None:
        """Consume raw checkpoint MXFP4 tensors for local experts and pack into backend layout."""

    @abstractmethod
    def apply(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Execute local expert MLP for all tokens in `x` (returning zeros for remote experts)."""
