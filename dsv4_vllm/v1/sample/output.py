"""SamplerOutput mirroring `vllm/v1/worker/gpu/sample/output.py`."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplerOutput:
    """Unified GPU output returned by `Sampler` and `RejectionSampler`."""

    # [num_reqs, max_emit] int64
    sampled_token_ids: torch.Tensor
    # [num_reqs] int64 (0 for non-final prefill chunks, 1 for standard/final prefill, 1..K+1 for spec)
    num_sampled: torch.Tensor
    # [num_reqs] int64 (0 for non-final/standard/prefill, (K+1) - num_sampled for spec decode)
    num_rejected: torch.Tensor
