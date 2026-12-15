"""DeepSeek-V4 softplus-sqrt / token-hash router mirroring vLLM's GateLinear + router."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....kernels.native import native_ops


class DeepseekV4Router(nn.Module):
    """Routes each token to top-k experts (or token-hash expert on early layers)."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        routed_scaling_factor: float,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor
        self.gate_weight: torch.Tensor | None = None
        self.bias: torch.Tensor | None = None
        self.hash_table: torch.Tensor | None = None

    def load_tensors(
        self,
        gate_weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        hash_table: torch.Tensor | None = None,
    ) -> None:
        self.gate_weight = gate_weight
        self.bias = bias
        self.hash_table = None if hash_table is None else hash_table.int()

    def forward(
        self, x: torch.Tensor, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.gate_weight is not None
        # Matches vLLM GateLinear BF16 fallback on SM120.
        logits = F.linear(x, self.gate_weight).float()
        weights = torch.empty((len(logits), self.top_k), device=x.device, dtype=torch.float32)
        selected = torch.empty_like(weights, dtype=torch.int32)
        native_ops().topk_softplus_sqrt(
            weights,
            selected,
            torch.empty_like(selected),
            logits,
            True,
            self.routed_scaling_factor,
            self.bias,
            token_ids.to(self.hash_table.dtype) if self.hash_table is not None else None,
            self.hash_table,
            None,
        )
        return weights, selected
