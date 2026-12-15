"""Modular FusedMoE layer mirroring `vllm/model_executor/layers/fused_moe/`."""

from .config import FusedMoEConfig, FusedMoEParallelConfig
from .layer import FusedMoE
from .oracle import select_mxfp4_experts
from .router import DeepseekV4Router

__all__ = [
    "DeepseekV4Router",
    "FusedMoE",
    "FusedMoEConfig",
    "FusedMoEParallelConfig",
    "select_mxfp4_experts",
]
