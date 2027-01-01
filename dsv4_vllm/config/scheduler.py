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
    dp_coalesce_ms: int = 15
    dp_prefill_defer_steps: int = 14

    def padded_token_capacity(self, tp_size: int) -> int:
        """Storage limit shared by LSE and worker buffers, including TBO alignment."""
        unit = 2 * max(1, tp_size)
        limit = max(16, self.max_num_batched_tokens, self.max_num_seqs)
        return (limit + unit - 1) // unit * unit

    def __post_init__(self) -> None:
        if self.dp_coalesce_ms < 0 or self.dp_prefill_defer_steps < 0:
            raise ValueError("DP waiting limits must be nonnegative")
        if self.max_num_seqs < 1 or self.max_num_batched_tokens < 1:
            raise ValueError("max_num_seqs and max_num_batched_tokens must be >= 1")
