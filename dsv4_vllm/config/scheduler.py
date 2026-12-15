"""SchedulerConfig mirroring `vllm/config/scheduler.py`."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SchedulerConfig:
    """Continuous batching, chunked prefill, and async scheduling limits."""

    max_num_seqs: int = 128
    max_num_batched_tokens: int = 2048
    async_scheduling: bool = True
    reserve_full_isl: bool = True
    freeze_gc: bool = True

    def __post_init__(self) -> None:
        if self.max_num_seqs < 1 or self.max_num_batched_tokens < 1:
            raise ValueError("max_num_seqs and max_num_batched_tokens must be >= 1")
