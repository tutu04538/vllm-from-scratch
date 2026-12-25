"""Unified token-budget Scheduler mirroring `vllm/v1/core/sched/scheduler.py`.

Supports:
- FCFS continuous batching with unified token budget (native chunked prefill)
- Recompute-based preemption (LIFO victim eviction on KV block pressure)
- Hybrid KV cache sliding-window immediate recycling with async/spec safety guard
- Speculative decoding (DSpark) scheduling & partial-rejection position rollback
- Clean hook methods (`_update_after_schedule`, `_update_request_with_output`)
  subclassed by `AsyncScheduler` (1:1 with vLLM 0.28.0).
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
        self.num_sampled_tokens_per_step = 1

        self.requests: dict[str, Request] = {}
        self.running: list[Request] = []
        self.waiting: deque[Request] = deque()
        self.finished_req_ids: set[str] = set()
        self.num_preemptions = 0
        self._last_block_ids: dict[str, tuple[tuple[int, ...], ...]] = {}
        self._deferred_kv_free: list[str] = []

    def has_unfinished_requests(self) -> bool:
        return bool(self.requests)

    def has_requests(self) -> bool:
        """True if any unfinished request OR pending worker cleanup exists."""
        return bool(self.requests or self.finished_req_ids or self._deferred_kv_free)

    def add_request(self, request: Request) -> None:
        if request.request_id in self.requests:
            raise ValueError(f"Duplicate active request_id: {request.request_id!r}")
        request.status = RequestStatus.WAITING
        self.requests[request.request_id] = request
        self.waiting.append(request)

    def finish_requests(
        self,
        request_ids: list[str],
        status: RequestStatus,
        *,
        defer_kv_free: bool = False,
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
            if defer_kv_free:
                self._deferred_kv_free.append(req_id)
            else:
                self.kv_cache_manager.free(req_id)
                self._last_block_ids.pop(req_id, None)
                self.finished_req_ids.add(req_id)
            removed.append(req_id)
        return removed

    def flush_deferred_kv_free(self) -> list[str]:
        if not self._deferred_kv_free:
            return []
        freed = list(self._deferred_kv_free)
        self._deferred_kv_free.clear()
        for rid in freed:
            self.kv_cache_manager.free(rid)
            self._last_block_ids.pop(rid, None)
            self.finished_req_ids.add(rid)
        return freed

    def update_draft_token_ids(self, draft_token_ids: dict[str, list[int]]) -> None:
        """Populate concrete draft tokens in sync mode (async mode uses [-1]*K placeholders)."""
        for req_id, drafts in draft_token_ids.items():
            req = self.requests.get(req_id)
            if req is None:
                continue
            limit = max(
                0,
                min(
                    req.max_tokens - req.num_output_tokens - 1,
                    self.max_model_len - req.num_tokens - 1,
                ),
            )
            req.spec_token_ids = list(drafts[:limit])

    def _compute_base_tokens(self, req: Request, token_budget: int) -> int:
        start = req.num_computed_tokens
        pending = req.num_tokens + req.num_output_placeholders - start
        return min(pending, token_budget, self.max_model_len - 1 - start)

    def schedule(
        self,
        *,
        admit_waiting: bool = True,
        num_spec_tokens_to_schedule: int | None = None,
        dspark_active: bool | None = None,
    ) -> SchedulerOutput:
        token_budget = self.max_num_batched_tokens
        scheduled_new: list[NewRequestData] = []
        cached_ids: list[str] = []
        cached_new_blocks: dict[str, tuple[tuple[int, ...], ...]] = {}
        cached_computed: dict[str, int] = {}
        resumed: set[str] = set()
        num_scheduled_tokens: dict[str, int] = {}
        spec_decode_tokens: dict[str, list[int]] = {}
        preempted_ids: list[str] = []

        if dspark_active is None:
            dspark_active = self.num_spec_tokens > 0
        k_next = (
            self.num_spec_tokens
            if num_spec_tokens_to_schedule is None
            else num_spec_tokens_to_schedule
        )

        # 1) Schedule RUNNING requests first (FCFS) with LIFO preemption on KV exhaustion.
        idx = 0
        while idx < len(self.running) and token_budget > 0:
            req = self.running[idx]
            base = self._compute_base_tokens(req, token_budget)
            if base <= 0:
                idx += 1
                continue

            draft: list[int] = []
            # Universal decode-boundary check (valid for BOTH sync and AsyncScheduler!):
            # req.num_computed_tokens == req.num_tokens + req.num_output_placeholders - 1
            is_decode_ready = (
                req.num_computed_tokens
                == req.num_tokens + req.num_output_placeholders - 1
            )
            if (
                dspark_active
                and self.num_spec_tokens > 0
                and req.spec_token_ids
                and is_decode_ready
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
            while self.kv_cache_manager.allocate_slots(req, total_new) is None:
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
        # Account for Worker-resident slots still occupied by `_deferred_kv_free`
        # (async step-in-flight frees) and `PREEMPTED` requests awaiting resume,
        # so Worker `RequestState` / `BlockTables` slot pools can never exhaust.
        preempted_waiting = sum(
            1 for r in self.waiting if r.status == RequestStatus.PREEMPTED
        )
        while (
            admit_waiting
            and self.waiting
            and token_budget > 0
            and len(self.running) < self.max_num_seqs
            and not preempted_ids
        ):
            req = self.waiting[0]
            was_preempted = req.status == RequestStatus.PREEMPTED
            if (
                not was_preempted
                and (len(self.running) + len(self._deferred_kv_free) + preempted_waiting)
                >= self.max_num_seqs
            ):
                break
            computed_blocks = None
            num_hit_tokens = 0
            if self.kv_cache_manager.enable_caching and req.num_computed_tokens == 0:
                # When DSpark is enabled, keep >=128 trailing prompt tokens uncached so
                # the 128-token ring draft KV cache is 100% populated by the delta prefill.
                min_uncached = 128 if self.num_spec_tokens > 0 else 1
                computed_blocks, num_hit_tokens = self.kv_cache_manager.get_computed_blocks(
                    req, max_hit_tokens=max(0, req.num_tokens - min_uncached)
                )
                if num_hit_tokens > 0:
                    req.num_computed_tokens = num_hit_tokens

            count = self._compute_base_tokens(req, token_budget)
            if count <= 0:
                if num_hit_tokens > 0:
                    req.num_computed_tokens = 0
                break
            if (
                self.kv_cache_manager.allocate_slots(
                    req,
                    count,
                    new_computed_blocks=computed_blocks,
                    reserve_full_history=self.reserve_full_isl,
                )
                is None
            ):
                if num_hit_tokens > 0:
                    req.num_computed_tokens = 0
                break
            if was_preempted:
                preempted_waiting -= 1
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
                    prompt_token_ids=list(req.all_token_ids),
                    sampling_params=req.sampling_params,
                    block_ids=blocks,
                    num_computed_tokens=req.num_computed_tokens,
                )
            )
            num_scheduled_tokens[req_id] = count
            token_budget -= count

        finished = self.finished_req_ids
        self.finished_req_ids = set()
        scheduler_output = SchedulerOutput(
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
            num_spec_tokens_to_schedule=k_next if dspark_active else 0,
            dspark_active=dspark_active,
        )
        self._update_after_schedule(scheduler_output)
        return scheduler_output

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        """Advance `num_computed_tokens` and `is_prefill_chunk` (overridden by `AsyncScheduler`)."""
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        for req_id, count in scheduler_output.num_scheduled_tokens.items():
            req = self.requests[req_id]
            req.num_computed_tokens += count
            target = (
                req.num_tokens
                + req.num_output_placeholders
                + len(spec_decode_tokens.get(req_id, ()))
            )
            req.is_prefill_chunk = req.num_computed_tokens < target

    def _update_request_with_output(
        self,
        req: Request,
        new_token_ids: list[int],
        num_spec: int,
        *,
        is_stale: bool = False,
    ) -> tuple[list[int], RequestStatus | None]:
        committed: list[int] = []
        finish_status: RequestStatus | None = None
        for tok in new_token_ids:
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

        if not is_stale and num_spec > 0:
            rejected = num_spec - max(0, len(new_token_ids) - 1)
            if rejected > 0:
                req.num_computed_tokens = max(0, req.num_computed_tokens - rejected)

        return committed, finish_status

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
        *,
        in_flight_window: int = 0,
        defer_kv_free: bool = False,
    ) -> list[RequestOutputDelta]:
        deltas: list[RequestOutputDelta] = []
        to_finish: list[tuple[str, RequestStatus]] = []

        step_starts = dict(scheduler_output.scheduled_cached_reqs.num_computed_tokens)
        for nr in scheduler_output.scheduled_new_reqs:
            step_starts[nr.req_id] = nr.num_computed_tokens

        for req_id, tokens in zip(
            model_runner_output.req_ids, model_runner_output.sampled_token_ids
        ):
            req = self.requests.get(req_id)
            if req is None:
                continue  # Already finished by an earlier in-flight async step.
            if not tokens:
                continue

            is_stale = req.status != RequestStatus.RUNNING
            num_spec = len(
                scheduler_output.scheduled_spec_decode_tokens.get(req_id, ())
            )
            committed, finish_status = self._update_request_with_output(
                req, tokens, num_spec, is_stale=is_stale
            )

            # Register completed 256-token prefix blocks BEFORE sliding-window eviction or free!
            if not is_stale and self.kv_cache_manager.enable_caching:
                s_pos = step_starts.get(req_id, 0)
                s_cnt = scheduler_output.num_scheduled_tokens.get(req_id, 0)
                if s_pos < req.num_prompt_tokens:
                    gpu_valid_pos = s_pos + s_cnt
                else:
                    gpu_valid_pos = s_pos + len(tokens)
                self.kv_cache_manager.cache_blocks(req, gpu_valid_pos)

            # Immediately recycle out-of-window sliding blocks once committed_pos is finalized.
            # `req.num_output_placeholders` automatically equals the exact in-flight token
            # window (0 in sync, 1 in async non-DSpark, 1+K in async DSpark).
            if finish_status is None and not is_stale:
                guard = max(in_flight_window, req.num_output_placeholders)
                safe_pos = max(0, req.num_computed_tokens - guard)
                if self.kv_cache_manager.remove_skipped_blocks(req_id, safe_pos):
                    self._last_block_ids.pop(req_id, None)

            reason = None if finish_status is None else finish_status.value
            deltas.append(RequestOutputDelta(req_id, committed, reason))
            if finish_status is not None:
                to_finish.append((req_id, finish_status))

        # Cache & recycle sliding-window blocks right after non-final chunked prefill chunks.
        for req_id, s_cnt in scheduler_output.num_scheduled_tokens.items():
            if req_id in model_runner_output.req_id_to_index:
                continue
            req = self.requests.get(req_id)
            if req is not None and req.status == RequestStatus.RUNNING:
                if self.kv_cache_manager.enable_caching:
                    gpu_valid_pos = step_starts.get(req_id, 0) + s_cnt
                    self.kv_cache_manager.cache_blocks(req, gpu_valid_pos)
                if self.kv_cache_manager.remove_skipped_blocks(
                    req_id, max(0, req.num_computed_tokens - req.num_output_placeholders)
                ):
                    self._last_block_ids.pop(req_id, None)

        if not self.async_scheduling and model_runner_output.draft_token_ids:
            self.update_draft_token_ids(model_runner_output.draft_token_ids)

        for req_id, status in to_finish:
            self.finish_requests([req_id], status, defer_kv_free=defer_kv_free)
        return deltas
