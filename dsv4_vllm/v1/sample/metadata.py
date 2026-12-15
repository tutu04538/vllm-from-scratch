"""SamplingMetadata mirroring `vllm/v1/worker/gpu/sample/metadata.py`."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ...sampling_params import SamplingParams


@dataclass
class SamplingMetadata:
    """Separates stochastic batch rows from greedy rows so greedy stays 100% inside CUDA Graph."""

    stochastic_rows: dict[int, tuple[SamplingParams, torch.Generator | None]] = field(
        default_factory=dict
    )

    @property
    def has_stochastic(self) -> bool:
        return bool(self.stochastic_rows)
