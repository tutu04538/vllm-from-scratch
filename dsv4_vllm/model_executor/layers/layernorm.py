"""RMSNorm layer mirroring `vllm/model_executor/layers/layernorm.py`."""

from __future__ import annotations

import torch
import torch.nn as nn

from ...kernels.qkv_norm import fused_q_kv_rmsnorm
from ...kernels.rms_norm import rms_norm


class RMSNorm(nn.Module):
    """FP32-accumulated Triton RMSNorm for arbitrary hidden dimensions."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, device: torch.device | None = None) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.weight = nn.Parameter(
            torch.empty(hidden_size, dtype=torch.bfloat16, device=device), requires_grad=False
        )

    def load_weight(self, weight: torch.Tensor) -> None:
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.variance_epsilon)


__all__ = ["RMSNorm", "fused_q_kv_rmsnorm", "rms_norm"]
