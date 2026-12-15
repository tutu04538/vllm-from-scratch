"""Unified token-budget Scheduler & AsyncScheduler mirroring `vllm/v1/core/sched/`.

Supports:
- FCFS continuous batching with unified token budget (native chunked prefill)
- Recompute-based preemption (LIFO victim eviction on KV block pressure)
- AsyncScheduler output placeholder overlap (step N+1 scheduled before step N D2H)
- Speculative decoding (DSpark) scheduling and partial-rejection position rollback
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ....config.scheduler import SchedulerConfig
from ...request import Request, RequestStatus
from ..kv_cache_coordinator import KVCacheManager
from .output import (
    CachedRequestData,
    ModelRunnerOutput,
    NewRequestData,
    SchedulerOutput,
)


@dataclass
class RequestOutputDelta:
    request_id: str
    new_token_ids: list[int]
    finish_reason: str | None


class Scheduler:
    """V1 unified token-budget scheduler mirroring `vllm/v1/core/sched/scheduler.py`."""

    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        kv_cache_manager: KVCacheManager,
        max_model_len: int,
    ) -> None:
        self.scheduler_config = scheduler_config
        self.kv_cache_manager = kv_cache_manager
        self.max_model_len = max_model_len
        self.max_num_seqs = scheduler_config.max_num_seqs
        self.max_num_batched_tokens = scheduler_config.max_num_batched_tokens
        self.reserve_full_isl = scheduler_config.reserve_full_isl
        self.async_scheduling = False
        self.num_spec_tokens = 0

        self.requests: dict[str, Request] = {}
        self.running: list[Request] = []
        self.waiting: deque[Request] = deque()
        self.finished_req_ids: set[str] = set()
        self.num_preemptions = 0
        self._last_block_ids: dict[str, tuple[tuple[int, ...], ...]] = {}

    def has_unfinished_requests(self) -> bool:
        return bool(self.requests)

    def add_request(self, request: Request) -> None:
        if request.request_id in self.requests:
            raise ValueError(f"Duplicate active request_id: {request.request_id!r}")
        request.status = RequestStatus.WAITING
        self.requests[request.request_id] = request
        self.waiting.append(request)

    def finish_requests(
        self, request_ids: list[str], status: RequestStatus
    ) -> list[str]:
        removed: list[str] = []
        for req_id in request_ids:
            req = self.requests.pop(req_id, None)
            if req is None:
                continue
            req.status = status
            req.finish_reason = status.value
            if req in self.running:
                self.running.remove(req)
            elif req in self.waiting:
                self.waiting.remove(req)
            self.kv_cache_manager.free(req_id)
            self._last_block_ids.pop(req_id, None)
            self.finished_req_ids.add(req_id)
            removed.append(req_id)
        return removed

    def _compute_base_tokens(self, req: Request, token_budget: int) -> int:
        start = req.num_computed_tokens
        pending = req.num_tokens + req.num_output_placeholders - start
        return min(pending, token_budget, self.max_model_len - 1 - start)

    def schedule(self) -> SchedulerOutput:
        token_budget = self.max_num_batched_tokens
        scheduled_new: list[NewRequestData] = []
        cached_ids: list[str] = []
        cached_new_blocks: dict[str, tuple[tuple[int, ...], ...]] = {}
        cached_computed: dict[str, int] = {}
        resumed: set[str] = set()
        num_scheduled_tokens: dict[str, int] = {}
        spec_decode_tokens: dict[str, list[int]] = {}
        preempted_ids: list[str] = []

        # 1) Schedule RUNNING requests first (FCFS) with LIFO preemption on KV exhaustion.
        idx = 0
        while idx < len(self.running) and token_budget > 0:
            req = self.running[idx]
            base = self._compute_base_tokens(req, token_budget)
            if base <= 0:
                idx += 1
                continue

            draft: list[int] = []
            if (
                self.num_spec_tokens > 0
                and req.spec_token_ids
                and req.num_output_placeholders == 0
                and req.num_computed_tokens == req.num_tokens - 1
            ):
                room = min(
                    self.num_spec_tokens,
                    len(req.spec_token_ids),
                    token_budget - base,
                    self.max_model_len - 1 - (req.num_computed_tokens + base),
                )
                if room > 0:
                    draft = list(req.spec_token_ids[:room])

            total_new = base + len(draft)
            while (
                self.kv_cache_manager.allocate_slots(req, total_new) is None
            ):
                victim = self.running.pop()
                self.kv_cache_manager.free(victim.request_id)
                self._last_block_ids.pop(victim.request_id, None)
                victim.reset_for_preemption()
                self.waiting.appendleft(victim)
                preempted_ids.append(victim.request_id)
                self.num_preemptions += 1
                if victim is req:
                    break
            else:
                req_id = req.request_id
                blocks = self.kv_cache_manager.get_block_ids(req_id)
                if self._last_block_ids.get(req_id) != blocks:
                    cached_new_blocks[req_id] = blocks
                    self._last_block_ids[req_id] = blocks
                cached_ids.append(req_id)
                cached_computed[req_id] = req.num_computed_tokens
                num_scheduled_tokens[req_id] = total_new
                if draft:
                    spec_decode_tokens[req_id] = draft
                req.spec_token_ids = []
                token_budget -= total_new
                idx += 1
                continue
            break

        # 2) Admit WAITING requests if no preemption happened and capacity allows.
        while (
            self.waiting
            and token_budget > 0
            and len(self.running) < self.max_num_seqs
            and not preempted_ids
        ):
            req = self.waiting[0]
            count = self._compute_base_tokens(req, token_budget)
            if count <= 0:
                break
            if (
                self.kv_cache_manager.allocate_slots(
                    req, count, reserve_full_history=self.reserve_full_isl
                )
                is None
            ):
                break
            was_preempted = req.status == RequestStatus.PREEMPTED
            self.waiting.popleft()
            req.status = RequestStatus.RUNNING
            self.running.append(req)
            req_id = req.request_id
            blocks = self.kv_cache_manager.get_block_ids(req_id)
            self._last_block_ids[req_id] = blocks
            if was_preempted:
                resumed.add(req_id)
            scheduled_new.append(
                NewRequestData(
                    req_id=req_id,
                    prompt_token_ids=req.all_token_ids,
                    sampling_params=req.sampling_params,
                    block_ids=blocks,
                    num_computed_tokens=req.num_computed_tokens,
                )
            )
            num_scheduled_tokens[req_id] = count
            token_budget -= count

        # 3) Advance computed counts & optional async output placeholders.
        for req_id, count in num_scheduled_tokens.items():
            req = self.requests[req_id]
            req.num_computed_tokens += count
            target = (
                req.num_tokens
                + req.num_output_placeholders
                + len(spec_decode_tokens.get(req_id, ()))
            )
            req.is_prefill_chunk = req.num_computed_tokens < target
            if (
                self.async_scheduling
                and self.num_spec_tokens == 0
                and not req.is_prefill_chunk
            ):
                req.num_output_placeholders += 1

        finished = self.finished_req_ids
        self.finished_req_ids = set()
        return SchedulerOutput(
            scheduled_new_reqs=scheduled_new,
            scheduled_cached_reqs=CachedRequestData(
                req_ids=cached_ids,
                new_block_ids=cached_new_blocks,
                num_computed_tokens=cached_computed,
                resumed_from_preemption=resumed,
            ),
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
            scheduled_spec_decode_tokens=spec_decode_tokens,
            finished_req_ids=finished,
            preempted_req_ids=preempted_ids,
        )

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> list[RequestOutputDelta]:
        deltas: list[RequestOutputDelta] = []
        to_finish: list[tuple[str, RequestStatus]] = []

        for req_id, tokens in zip(
            model_runner_output.req_ids, model_runner_output.sampled_token_ids
        ):
            req = self.requests.get(req_id)
            if req is None:
                continue  # Already finished by an earlier in-flight async step.
            if not tokens:
                continue

            committed: list[int] = []
            finish_status: RequestStatus | None = None
            for tok in tokens:
                req.all_token_ids.append(tok)
                committed.append(tok)
                if tok in req.stop_ids:
                    finish_status = RequestStatus.FINISHED_STOPPED
                    break
                if (
                    req.num_tokens >= self.max_model_len
                    or req.num_output_tokens >= req.max_tokens
                ):
                    finish_status = RequestStatus.FINISHED_LENGTH_CAPPED
                    break

            if self.async_scheduling and req.num_output_placeholders > 0:
                req.num_output_placeholders -= 1

            num_spec = len(
                scheduler_output.scheduled_spec_decode_tokens.get(req_id, ())
            )
            if num_spec:
                rejected = num_spec - max(0, len(committed) - 1)
                if rejected:
                    req.num_computed_tokens -= rejected

            # Immediately recycle out-of-window sliding blocks back to the unified BlockPool
            # once committed_pos is finalized (safe for both AsyncScheduler and DSpark rollback).
            if finish_status is None:
                safe_pos = max(0, req.num_computed_tokens - (1 if self.async_scheduling else 0))
                if self.kv_cache_manager.remove_skipped_blocks(req_id, safe_pos):
                    self._last_block_ids.pop(req_id, None)

            reason = None if finish_status is None else finish_status.value
            deltas.append(RequestOutputDelta(req_id, committed, reason))
            if finish_status is not None:
                to_finish.append((req_id, finish_status))

        # Also recycle sliding-window blocks right after non-final chunked prefill chunks
        # so multi-chunk long prompts (e.g. 4K+) only hold O(window) SWA/state blocks.
        for req_id in scheduler_output.num_scheduled_tokens:
            if req_id in model_runner_output.req_id_to_index:
                continue
            req = self.requests.get(req_id)
            if req is not None and self.kv_cache_manager.remove_skipped_blocks(
                req_id, req.num_computed_tokens
            ):
                self._last_block_ids.pop(req_id, None)

        for req_id, status in to_finish:
            self.finish_requests([req_id], status)
        return deltas


class AsyncScheduler(Scheduler):
    """V1 AsyncScheduler enabling lookahead scheduling while GPU executes previous decode."""

    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        kv_cache_manager: KVCacheManager,
        max_model_len: int,
    ) -> None:
        super().__init__(scheduler_config, kv_cache_manager, max_model_len)
        self.async_scheduling = bool(scheduler_config.async_scheduling)
