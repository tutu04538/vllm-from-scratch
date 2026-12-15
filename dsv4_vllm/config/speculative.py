"""SpeculativeConfig mirroring `vllm/config/speculative.py` for DSpark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class SpeculativeConfig:
    """DSpark speculative decoding parameters."""

    method: Literal["dspark"] | None = None
    num_speculative_tokens: int = 3
    max_batch_per_replica: int = 16
    verifier: Literal["block", "serial"] = "block"
    adaptive_k: bool = False

    def __post_init__(self) -> None:
        if self.method is not None and not 1 <= self.num_speculative_tokens <= 5:
            raise ValueError("num_speculative_tokens must be in 1..5")
