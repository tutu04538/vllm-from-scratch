"""KernelConfig mirroring `vllm/config/kernel.py` for MoE, mHC, and compressor backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MoEBackendName = Literal["marlin", "deep_gemm", "hybrid"]
MHCBackendName = Literal["triton", "tilelang"]
CompressBackendName = Literal["triton", "cute"]


@dataclass
class KernelConfig:
    """Backend selection for DeepSeek-V4 SM120 operators."""

    moe_backend: MoEBackendName = "marlin"
    # When moe_backend == "hybrid", switch to DeepGEMM when tokens_per_expert >= threshold.
    moe_hybrid_tokens_per_expert_threshold: float = 24.0
    mhc_backend: MHCBackendName = "triton"
    compress_backend: CompressBackendName = "triton"

    def __post_init__(self) -> None:
        if self.moe_backend not in ("marlin", "deep_gemm", "hybrid"):
            raise ValueError(f"Unsupported moe_backend: {self.moe_backend!r}")
        if self.mhc_backend not in ("triton", "tilelang"):
            raise ValueError(f"Unsupported mhc_backend: {self.mhc_backend!r}")
        if self.compress_backend not in ("triton", "cute"):
            raise ValueError(f"Unsupported compress_backend: {self.compress_backend!r}")
