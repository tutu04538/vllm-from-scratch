"""Sampling & speculative verification package mirroring `vllm/v1/worker/gpu/sample/`."""

from .metadata import SamplingMetadata
from .output import SamplerOutput
from .rejection_sampler import (
    RejectionSampler,
    _onehot_rejection_gpu_uniform,
    greedy_prefix,
    rejection_sample_prefix,
)
from .sampler import Sampler, prepare_probs, sample_from_logits
from .states import SamplingStates

__all__ = [
    "RejectionSampler",
    "Sampler",
    "SamplerOutput",
    "SamplingMetadata",
    "SamplingStates",
    "_onehot_rejection_gpu_uniform",
    "greedy_prefix",
    "prepare_probs",
    "rejection_sample_prefix",
    "sample_from_logits",
]
