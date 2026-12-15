"""MoE backend oracle mirroring `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py`."""

from __future__ import annotations

import torch

from .config import FusedMoEConfig
from .experts.base import FusedMoEExperts
from .experts.deep_gemm import DeepGemmMxfp4Experts
from .experts.marlin import MarlinMxfp4Experts
from .experts.sm120_fp4 import Sm120Mxfp4W4A8Experts


def select_mxfp4_experts(
    moe_config: FusedMoEConfig, device: torch.device
) -> FusedMoEExperts:
    """Instantiate the configured MXFP4 expert execution backend."""
    backend = moe_config.moe_backend
    if backend == "marlin":
        return MarlinMxfp4Experts(moe_config, device)
    if backend == "sm120_fp4":
        return Sm120Mxfp4W4A8Experts(moe_config, device)
    if backend == "deep_gemm":
        return DeepGemmMxfp4Experts(moe_config, device, dispatch_mode="contiguous")
    if backend == "deep_gemm_masked":
        return DeepGemmMxfp4Experts(moe_config, device, dispatch_mode="masked")
    if backend == "hybrid":
        # Single native MXFP4 weight copy: contiguous for prefill, masked/custom for decode.
        return DeepGemmMxfp4Experts(moe_config, device, dispatch_mode="auto")
    raise ValueError(f"Unsupported moe_backend: {backend!r}")
