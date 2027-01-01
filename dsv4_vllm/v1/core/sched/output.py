"""SchedulerOutput & ModelRunnerOutput mirroring `vllm/v1/core/sched/output.py`."""

from __future__ import annotations

from dataclasses import dataclass, field

from ....sampling_params import SamplingParams


@dataclass
class NewRequestData:
    """Data transferred once when a waiting request enters the running batch."""

    req_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    block_ids: tuple[tuple[int, ...], ...]
    num_computed_tokens: int = 0
    rng_seed: int | None = None


@dataclass
class CachedRequestData:
    """Delta state for requests already resident in MRV2 `RequestState`."""

    req_ids: list[str]
    new_block_ids: dict[str, tuple[tuple[int, ...], ...]]
    num_computed_tokens: dict[str, int]
    resumed_from_preemption: set[str] = field(default_factory=set)


@dataclass
class SchedulerOutput:
    """Exact per-step plan passed from `Scheduler.schedule()` to `GPUModelRunner.execute_model()`."""

    scheduled_new_reqs: list[NewRequestData]
    scheduled_cached_reqs: CachedRequestData
    num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int
    scheduled_spec_decode_tokens: dict[str, list[int]] = field(default_factory=dict)
    finished_req_ids: set[str] = field(default_factory=set)
    preempted_req_ids: list[str] = field(default_factory=list)
    num_spec_tokens_to_schedule: int = 0
    dspark_active: bool = False


@dataclass
class ModelRunnerOutput:
    """Per-step sampled/verified token IDs returned by `GPUModelRunner` to `Scheduler.update_from_output()`."""

    req_ids: list[str]
    req_id_to_index: dict[str, int]
    sampled_token_ids: list[list[int]]
    draft_token_ids: dict[str, list[int]] | None = None
