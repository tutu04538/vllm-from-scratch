"""SpeculativeConfig mirroring `vllm/config/speculative.py` for DSpark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .compilation import DEFAULT_CAPTURE_SIZES


def select_dspark_k(
    active_reqs: int, max_candidates: int, adaptive_k: bool,
    graph_rows: int = max(DEFAULT_CAPTURE_SIZES),
) -> int:
    """Fit K+1 target rows per request into the largest verification graph.

    The load gate is separate. No graphs means no measured crossover, so
    keep the previous eager policy. Fixed K is never silently shortened.
    """
    if max_candidates <= 0:
        return 0
    if not adaptive_k:
        return max_candidates
    if graph_rows <= 0:
        return min(max_candidates, 4 if active_reqs <= 2 else 3)
    return min(4, max_candidates, max(1, graph_rows // max(1, active_reqs) - 1))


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
