"""EngineCore mirroring `vllm/v1/engine/core.py`.

Owns:
- `GPUWorker` / `GPUModelRunner`
- `KVCacheManager` + `Scheduler` / `AsyncScheduler`
- Optional `DSparkProposer` (with dynamic admission/burst fallback to AsyncScheduler)
- `_WorkerGC` freeze (eliminates Python cyclic GC pauses during serving)
- `PendingAsyncDecode` lookahead pipeline (1-step CPU/GPU overlap)
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from ...config.vllm import VllmConfig
from ...distributed.parallel_state import get_dp_group, get_tp_group
from ...sampling_params import SamplingParams
from ..core.kv_cache_coordinator import KVCacheManager
from ..core.sched.output import ModelRunnerOutput, SchedulerOutput
from ..core.sched.scheduler import AsyncScheduler, Scheduler
from ..request import Request, RequestStatus
from ..sample.metadata import SamplingMetadata
from ..spec_decode.dspark_proposer import DSparkProposer, PendingDSparkStep
from ..worker.gpu.input_batch import InputBatch
from ..worker.gpu.worker import GPUWorker

_PENDING_TOKEN = -1


class _WorkerGC:
    """Freeze cyclic GC during active serving to eliminate stop-the-world spikes."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.was_enabled = False
        self.active = False

    def freeze(self) -> None:
        if not self.enabled or self.active:
            return
        self.was_enabled = gc.isenabled()
        gc.collect()
        gc.freeze()
        gc.disable()
        self.active = True

    def restore(self) -> None:
        if not self.active:
            return
        gc.unfreeze()
        if self.was_enabled:
            gc.enable()
        self.active = False


@dataclass
class PendingAsyncDecode:
    plan: SchedulerOutput
    ends: dict[str, int]
    host_tokens: torch.Tensor
    ready: torch.cuda.Event
    step_stats: dict[str, Any]
    step_start: float
    wait_start: float | None = None


class EngineCore:
    """Single-replica vLLM V1 EngineCore (coordinates TP ranks & optional DP sync)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        worker: GPUWorker,
        *,
        proposer: DSparkProposer | None = None,
        control_group=None,
        freeze_gc: bool = True,
        time_draft: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.worker = worker
        self.runner = worker.model_runner
        self.proposer = proposer
        self.control_group = control_group
        self.time_draft = time_draft

        sc = vllm_config.scheduler_config
        mc = vllm_config.model_config
        cc = vllm_config.cache_config
        self.dp_size = get_dp_group().world_size
        self.max_len = mc.max_model_len
        self.eos_token_id = mc.eos_token_id

        self.kv_manager = KVCacheManager(
            num_gpu_blocks=worker.num_blocks,
            max_model_len=mc.max_model_len,
            max_num_seqs=sc.max_num_seqs,
            max_num_batched_tokens=sc.max_num_batched_tokens,
            compress_ratios=worker.model.layer_compress_ratios(),
        )
        self.async_enabled = sc.async_scheduling
        self.scheduler = (
            AsyncScheduler(sc, self.kv_manager, max_model_len=mc.max_model_len)
            if self.async_enabled
            else Scheduler(sc, self.kv_manager, max_model_len=mc.max_model_len)
        )

        # Request slot management & per-request stochastic generators
        self.req_to_slot: dict[str, int] = {}
        self.free_slots: list[int] = list(range(sc.max_num_seqs, 0, -1))
        self.generators: dict[str, torch.Generator | None] = {}

        # Async lookahead state
        self.pending: PendingAsyncDecode | None = None
        self.pending_dspark: PendingDSparkStep | None = None
        self._deferred_events: list[tuple[str, list[int], str | None]] = []
        self._deferred_release_slots: list[tuple[str, int | None]] = []
        self.overlapped_steps = 0
        self._prefill_defer_steps = 0
        self.pinned_out = torch.empty(
            sc.max_num_batched_tokens, dtype=torch.long, pin_memory=True
        )

        # DSpark mode flag (automatically falls back to AsyncScheduler when overloaded)
        self._dspark_active = proposer is not None
        if proposer is not None:
            self.runner.defer_retirement = True
            self.runner.draft_hook = proposer.draft.make_target_hook()
            self.scheduler.num_spec_tokens = proposer.max_candidates

        self._gc = _WorkerGC(freeze_gc)
        self._gc.freeze()

    @property
    def active_count(self) -> int:
        return len(self.scheduler.requests)

    def has_work(self) -> bool:
        return (
            self.scheduler.has_unfinished_requests()
            or self.pending is not None
            or self.pending_dspark is not None
            or bool(self._deferred_events)
        )

    def _sync_int_max(self, values: list[int]) -> list[int]:
        if self.dp_size <= 1 or self.control_group is None:
            return values
        backend = dist.get_backend(self.control_group)
        dev = self.runner.device if backend == "nccl" else torch.device("cpu")
        t = torch.tensor(values, dtype=torch.int64, device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.control_group)
        return [int(v) for v in t.tolist()]

    def add_request(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams,
    ) -> None:
        if sampling_params.eos_token_id is None:
            sampling_params = SamplingParams(
                max_tokens=sampling_params.max_tokens,
                temperature=sampling_params.temperature,
                top_p=sampling_params.top_p,
                top_k=sampling_params.top_k,
                min_p=sampling_params.min_p,
                seed=sampling_params.seed,
                ignore_eos=sampling_params.ignore_eos,
                eos_token_id=self.eos_token_id,
                stop_token_ids=sampling_params.stop_token_ids,
            )
        req = Request(req_id, prompt_token_ids, sampling_params)
        self.scheduler.add_request(req)
        gen: torch.Generator | None = None
        if not sampling_params.is_greedy and sampling_params.seed is not None:
            gen = torch.Generator(device=self.runner.device)
            gen.manual_seed(sampling_params.seed)
        self.generators[req_id] = gen

    def abort_request(self, req_id: str) -> None:
        if self.pending is not None:
            ev, _ = self._drain_pending()
            self._deferred_events.extend(ev)
        if self.pending_dspark is not None:
            ev, _ = self._drain_pending_dspark(has_in_flight=False)
            self._deferred_events.extend(ev)
        self.scheduler.finish_requests([req_id], RequestStatus.FINISHED_ABORTED)
        self._release_request_resources(req_id)

    def _flush_deferred_releases(self) -> None:
        self.scheduler.flush_deferred_kv_free()
        if not self._deferred_release_slots:
            return
        pending_rels = list(self._deferred_release_slots)
        self._deferred_release_slots.clear()
        for rid, slot in pending_rels:
            if slot is not None:
                self.runner.block_tables.release_owner(slot)
                self.free_slots.append(slot)
            self.generators.pop(rid, None)
            if self.proposer is not None:
                self.proposer.clear_request(rid)

    def _release_request_resources(self, req_id: str) -> None:
        slot = self.req_to_slot.pop(req_id, None)
        if slot is not None:
            self.runner.block_tables.release_owner(slot)
            self.free_slots.append(slot)
        self.generators.pop(req_id, None)
        if self.proposer is not None:
            self.proposer.clear_request(req_id)

    def _ensure_slot(self, req_id: str) -> int:
        slot = self.req_to_slot.get(req_id)
        if slot is None:
            slot = self.free_slots.pop()
            self.req_to_slot[req_id] = slot
        return slot

    def _sync_block_tables(self, plan: SchedulerOutput) -> None:
        bt = self.runner.block_tables
        for rid in plan.preempted_req_ids:
            slot = self.req_to_slot.get(rid)
            if slot is not None:
                bt.release_owner(slot)
        for nr in plan.scheduled_new_reqs:
            slot = self._ensure_slot(nr.req_id)
            bt.stage_groups(slot, nr.block_ids, overwrite_all=True)
        cached = plan.scheduled_cached_reqs
        for rid in cached.req_ids:
            slot = self._ensure_slot(rid)
            if rid in cached.resumed_from_preemption or rid in cached.new_block_ids:
                bt.stage_groups(
                    slot,
                    self.kv_manager.coordinator.get_block_ids(rid),
                    overwrite_all=(rid in cached.resumed_from_preemption),
                )
        bt.apply_staged()

    def _build_batch_inputs(
        self, plan: SchedulerOutput, *, async_lookahead: bool
    ) -> tuple[
        list[int],
        list[int],
        list[int],
        dict[str, tuple[int, int, int]],
        dict[str, int],
        bool,
        list[int] | None,
        list[int] | None,
    ]:
        ids: list[int] = []
        positions: list[int] = []
        owners: list[int] = []
        spans: dict[str, tuple[int, int, int]] = {}
        ends: dict[str, int] = {}
        previous_rows: dict[int, int] | None = {} if async_lookahead else None
        is_prefill_or_mixed = False

        prev_ends = self.pending.ends if (async_lookahead and self.pending is not None) else {}

        for req_id, count in plan.num_scheduled_tokens.items():
            req = self.scheduler.requests[req_id]
            slot = self._ensure_slot(req_id)
            start = req.num_computed_tokens - count
            offset = len(ids)
            spans[req_id] = (offset, count, start)

            if count > 1 or start < req.num_prompt_tokens:
                if req_id not in plan.scheduled_spec_decode_tokens:
                    is_prefill_or_mixed = True
                elif start < req.num_prompt_tokens:
                    is_prefill_or_mixed = True

            spec_toks = plan.scheduled_spec_decode_tokens.get(req_id, ())
            base_count = count - len(spec_toks)
            for j in range(count):
                pos = start + j
                row_idx = len(ids)
                if j >= base_count and spec_toks:
                    tok = spec_toks[j - base_count]
                elif pos < len(req.all_token_ids):
                    tok = req.all_token_ids[pos]
                else:
                    tok = 0
                    if previous_rows is not None and req_id in prev_ends:
                        previous_rows[row_idx] = prev_ends[req_id]
                ids.append(tok)
                positions.append(pos)
                owners.append(slot)

            if not req.is_prefill_chunk:
                ends[req_id] = len(ids) - 1

        if is_prefill_or_mixed:
            sample_rows = []
            for rid, end_row in ends.items():
                k_spec = len(plan.scheduled_spec_decode_tokens.get(rid, ()))
                if k_spec > 0:
                    sample_rows.extend(range(end_row - k_spec, end_row + 1))
                else:
                    sample_rows.append(end_row)
        else:
            sample_rows = None
        return (
            ids,
            positions,
            owners,
            spans,
            ends,
            not is_prefill_or_mixed,
            sample_rows,
            previous_rows or None,
        )

    def _build_sampling_metadata(
        self, ends: dict[str, int]
    ) -> SamplingMetadata | None:
        stoch: dict[int, tuple[SamplingParams, torch.Generator | None]] = {}
        for req_id, row in ends.items():
            req = self.scheduler.requests.get(req_id)
            if req is not None and not req.sampling_params.is_greedy:
                stoch[row] = (req.sampling_params, self.generators.get(req_id))
        return SamplingMetadata(stochastic_rows=stoch) if stoch else None

    def _commit(
        self,
        plan: SchedulerOutput,
        ends: dict[str, int],
        sampled_list: list[int] | None,
        *,
        verified: dict[str, list[int]] | None = None,
        in_flight_window: int = 0,
    ) -> list[tuple[str, list[int], str | None]]:
        req_ids = list(ends.keys())
        req_id_to_index = {rid: i for i, rid in enumerate(req_ids)}
        if verified is not None:
            sampled_tokens = [verified[rid] for rid in req_ids]
        else:
            assert sampled_list is not None
            sampled_tokens = [[sampled_list[ends[rid]]] for rid in req_ids]

        out = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index=req_id_to_index,
            sampled_token_ids=sampled_tokens,
        )
        defer = in_flight_window > 0
        deltas = self.scheduler.update_from_output(
            plan, out, in_flight_window=in_flight_window, defer_kv_free=defer
        )
        events: list[tuple[str, list[int], str | None]] = list(self._deferred_events)
        self._deferred_events.clear()
        for d in deltas:
            events.append((d.request_id, d.new_token_ids, d.finish_reason))
            if d.finish_reason is not None:
                if defer:
                    slot = self.req_to_slot.pop(d.request_id, None)
                    self._deferred_release_slots.append((d.request_id, slot))
                else:
                    self._release_request_resources(d.request_id)
        return events

    def _drain_pending_dspark(
        self, *, has_in_flight: bool = False
    ) -> tuple[list[tuple[str, list[int], str | None]], dict[str, Any]]:
        assert self.pending_dspark is not None and self.proposer is not None
        p = self.pending_dspark
        self.pending_dspark = None
        ev, stats = self.proposer.drain_async_gpu_step(
            p,
            scheduler=self.scheduler,
            max_len=self.max_len,
            commit_fn=self._commit,
            has_in_flight=has_in_flight,
        )
        if not has_in_flight:
            self._flush_deferred_releases()
        return ev, stats

    def _sync_int_min(self, values: list[int]) -> list[int]:
        if self.dp_size <= 1 or self.control_group is None:
            return values
        backend = dist.get_backend(self.control_group)
        dev = self.runner.device if backend == "nccl" else torch.device("cpu")
        t = torch.tensor(values, dtype=torch.int64, device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=self.control_group)
        return [int(v) for v in t.tolist()]

    def _drain_pending(self) -> tuple[list[tuple[str, list[int], str | None]], dict[str, Any]]:
        assert self.pending is not None
        p = self.pending
        self.pending = None
        p.ready.synchronize()
        values = p.host_tokens.tolist()
        events = self._commit(p.plan, p.ends, values)
        p.step_stats["wall_ms"] = (time.perf_counter() - p.step_start) * 1000.0
        return events, p.step_stats

    def step(
        self, *, allow_graph: bool = True
    ) -> tuple[list[tuple[str, list[int], str | None]], dict[str, Any]]:
        """Execute one continuous-batching step (supports AsyncScheduler & DSpark)."""
        t0 = time.perf_counter()
        events: list[tuple[str, list[int], str | None]] = list(self._deferred_events)
        self._deferred_events.clear()

        # Materialize pending DSpark proposals if any.
        proposal_ms = 0.0
        if self.proposer is not None:
            proposal_ms = self.proposer.materialize_pending(self.max_len)

        # Dynamically choose DSpark vs AsyncScheduler based on global replica load.
        want_dspark = False
        if self.proposer is not None:
            local_load = len(self.scheduler.requests)
            max_load = self._sync_int_max([local_load])[0]
            want_dspark = max_load <= self.proposer.max_batch
            if want_dspark != self._dspark_active:
                if self.pending is not None:
                    ev, _ = self._drain_pending()
                    events.extend(ev)
                if self.pending_dspark is not None:
                    ev, _ = self._drain_pending_dspark(has_in_flight=False)
                    events.extend(ev)
                self._dspark_active = want_dspark
                self.runner.defer_retirement = want_dspark
                self.runner.draft_hook = (
                    self.proposer.draft.make_target_hook() if want_dspark else None
                )
                self.scheduler.num_spec_tokens = (
                    self.proposer.max_candidates if want_dspark else 0
                )
                if not want_dspark:
                    for req in self.scheduler.requests.values():
                        req.spec_token_ids.clear()
                    self.proposer.draft_probs.clear()

        # Wave-2 Anti-Stagger Long-Prefill Coalescing (DP2 + DSpark + busy decode):
        # Packed into 1 single Gloo all_reduce(MAX) using negation for MIN; skipped when DSpark is off.
        admit_waiting = True
        if self._dspark_active and self.dp_size > 1 and self.control_group is not None:
            inprog_rem = sum(
                max(0, r.num_prompt_tokens - r.num_computed_tokens)
                for r in self.scheduler.running
            )
            wait_rem = sum(r.num_prompt_tokens for r in self.scheduler.waiting)
            has_heavy_pf = int((inprog_rem + wait_rem) >= 1024)
            local_busy_decode = int(len(self.scheduler.running) >= 8 and inprog_rem < 1024)
            local_long_wait = int(
                bool(self.scheduler.waiting)
                and inprog_rem == 0
                and self.scheduler.waiting[0].num_prompt_tokens >= 2048
            )
            max_pf, max_lw, neg_min_pf, neg_min_busy = self._sync_int_max(
                [has_heavy_pf, local_long_wait, -has_heavy_pf, -local_busy_decode]
            )
            min_pf = -neg_min_pf
            min_busy = -neg_min_busy
            if (
                max_pf == 1
                and min_pf == 0
                and max_lw == 1
                and min_busy == 1
                and self._prefill_defer_steps < 14
            ):
                admit_waiting = False
                self._prefill_defer_steps += 1
            else:
                self._prefill_defer_steps = 0
        else:
            self._prefill_defer_steps = 0

        # ---- Path A1: GPU-side Async DSpark double-step overlap (vLLM V1 aligned) ----
        if self._dspark_active and self.proposer is not None:
            has_any_pending_dspark = self._sync_int_max(
                [int(self.pending_dspark is not None)]
            )[0]
            if has_any_pending_dspark:
                p_prev = self.pending_dspark
                if p_prev is None or len(p_prev.req_ids) == 0:
                    local_can_ds = int(
                        self.async_enabled
                        and not self.scheduler.waiting
                        and not self.scheduler.running
                    )
                else:
                    stride_next = p_prev.k_next + 1
                    local_can_ds = int(
                        self.async_enabled
                        and (not self.scheduler.waiting or not admit_waiting)
                        and bool(self.scheduler.running)
                        and p_prev.k_next > 0
                        and [r.request_id for r in self.scheduler.running] == p_prev.req_ids
                        and len(p_prev.req_ids) * stride_next <= self.proposer.draft.window
                        and all(
                            r.num_computed_tokens >= r.num_prompt_tokens
                            and r.num_output_tokens + 2 * stride_next < r.max_tokens
                            and r.num_tokens + 2 * stride_next < self.max_len
                            for r in self.scheduler.running
                        )
                        and self.scheduler.can_fit_next_dspark_step(p_prev.k_next)
                    )
                can_overlap_ds = bool(self._sync_int_min([local_can_ds])[0])
                if can_overlap_ds and p_prev is not None:
                    self.pending_dspark = None
                    plan_next = self.scheduler.schedule_dspark_lookahead(p_prev.k_next)
                    self._sync_block_tables(plan_next)
                    req_ids_n = [r.request_id for r in self.scheduler.running]
                    b_n = len(req_ids_n)
                    stride_n = p_prev.k_next + 1
                    local_rows_n = b_n * stride_n
                    ends_n = {rid: (i + 1) * stride_n - 1 for i, rid in enumerate(req_ids_n)}
                    global_rows_n, width_n = self._sync_int_max([local_rows_n, b_n])
                    k_next_2 = (
                        self.proposer.select_num_candidates(width_n) if width_n > 0 else 0
                    )
                    chosen_n = self.runner.cudagraph.match_bucket(
                        global_rows_n, decode=True, allow_graph=allow_graph
                    )
                    padded_n = chosen_n if chosen_n is not None else global_rows_n
                    if b_n > 0:
                        self.runner.buffers.prepare_dspark_lookahead_step(
                            p_prev.owners_gpu,
                            p_prev.bonus_tok_gpu,
                            p_prev.next_draft_gpu,
                            p_prev.new_pos_gpu,
                            padded_n,
                        )
                    else:
                        self.runner.buffers.prepare_step([], [], [], padded_n, self.runner.sampled)
                    max_pos_hint = max(
                        (r.num_computed_tokens for r in self.scheduler.running), default=0
                    )
                    sampled_gpu_n, step_stats_n = self.runner.execute_prepared_decode(
                        local_rows_n,
                        global_rows_n,
                        allow_graph=allow_graph,
                        max_pos_hint=max_pos_hint,
                    )
                    next_pending = self.proposer.launch_async_gpu_step(
                        runner=self.runner,
                        plan=plan_next,
                        ends=ends_n,
                        req_ids=req_ids_n,
                        owners_gpu=p_prev.owners_gpu,
                        sampled_gpu=sampled_gpu_n,
                        hidden_states=self.runner.last_hidden(local_rows_n),
                        local_logits=self.runner.last_local_logits(local_rows_n),
                        k_cur=p_prev.k_next,
                        k_next=k_next_2,
                        width=width_n,
                        is_stochastic=p_prev.is_stochastic,
                        uniform_params=p_prev.uniform_params,
                        step_stats=step_stats_n,
                        step_start=t0,
                    )
                    # Drain step t while step t+1 executes on GPU!
                    prev_ev, prev_stats = self.proposer.drain_async_gpu_step(
                        p_prev,
                        scheduler=self.scheduler,
                        max_len=self.max_len,
                        commit_fn=self._commit,
                        has_in_flight=True,
                    )
                    self.pending_dspark = next_pending
                    self.proposer.async_overlapped_steps += 1
                    self.overlapped_steps += 1
                    events.extend(prev_ev)
                    return events, prev_stats
                elif p_prev is not None:
                    ev_d, _ = self._drain_pending_dspark(has_in_flight=False)
                    events.extend(ev_d)

        # Check if we can overlap a pure-decode step with the previous pending GPU step.
        can_overlap = (
            self.async_enabled
            and not self._dspark_active
            and self.pending is not None
            and not self.scheduler.waiting
            and bool(self.scheduler.running)
            and all(
                r.num_computed_tokens >= r.num_prompt_tokens
                and r.num_output_tokens + 1 < r.max_tokens
                and r.num_tokens + 1 < self.max_len
                for r in self.scheduler.running
            )
        )
        # All DP replicas MUST enter the overlap agreement collective unconditionally
        # (even when one replica is idle with self.pending is None at con=1), otherwise
        # busy ranks call all_reduce(agree, size=1) while idle ranks jump to _sync_int_max(size=3)!
        if self.dp_size > 1 and self.control_group is not None:
            local_can = 1 if self.pending is None else int(can_overlap)
            agree = torch.tensor([local_can], dtype=torch.int64)
            if dist.get_backend(self.control_group) == "nccl":
                agree = agree.to(self.runner.device)
            dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=self.control_group)
            can_overlap = bool(agree.item())
        if self.pending is not None and not can_overlap:
            ev, _ = self._drain_pending()
            events.extend(ev)

        plan = self.scheduler.schedule(admit_waiting=admit_waiting)
        self._sync_block_tables(plan)

        # Free preempted/finished slots if any.
        for rid in plan.finished_req_ids:
            self._release_request_resources(rid)

        use_lookahead = self.pending is not None and can_overlap
        (
            ids,
            positions,
            owners,
            spans,
            ends,
            is_decode,
            sample_rows,
            previous_rows,
        ) = self._build_batch_inputs(plan, async_lookahead=use_lookahead)

        local_rows = len(ids)
        has_spec = bool(plan.scheduled_spec_decode_tokens)
        global_rows, any_mixed, any_spec = self._sync_int_max(
            [local_rows, int(not is_decode), int(has_spec)]
        )
        if global_rows == 0:
            if self.pending is not None:
                ev, stats = self._drain_pending()
                events.extend(ev)
                return events, stats
            if self.pending_dspark is not None:
                ev, stats = self._drain_pending_dspark(has_in_flight=False)
                events.extend(ev)
                return events, stats
            return events, {"active": 0, "global_rows": 0}

        decode_mode = not bool(any_mixed)
        tp_sz = max(1, get_tp_group().world_size)
        # Below global_rows=768 (e.g. Asym 512/4 at c=1), AgRs (80ms) beats A2A (90ms);
        # at >=768 (e.g. 969/64, 2048/64, 2048/2048), A2A + Prefill TBO wins decisively!
        unequal_dp_eager = (
            self.dp_size > 1
            and not decode_mode
            and global_rows >= 768
            and self.runner.supports_unequal_dp_eager
        )
        if not decode_mode:
            # Always bucket ALL Eager/Prefill steps (both symmetric AgRs and asymmetric A2A)
            # to pre-warmed buckets so odd remainder chunks (e.g. 168, 465, 819) NEVER trigger
            # a 1.7s DeepGEMM runtime JIT stall!
            raw_rows = local_rows if unequal_dp_eager else global_rows
            max_tok = self.runner.max_tokens
            _eager_buckets = (16, 32, 64, 128, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048)
            if raw_rows <= 16:
                step_rows = 16 if (unequal_dp_eager or raw_rows > 8) else max(tp_sz, ((raw_rows + tp_sz - 1) // tp_sz) * tp_sz)
            else:
                step_rows = next(
                    (b for b in _eager_buckets if b >= raw_rows and b <= max_tok),
                    min(max_tok, max(tp_sz, ((raw_rows + 255) // 256) * 256)),
                )
                step_rows = max(tp_sz, ((step_rows + tp_sz - 1) // tp_sz) * tp_sz)
        else:
            step_rows = global_rows

        use_prefill_tbo = False
        if (
            not decode_mode
            and global_rows >= 1024
            and self.runner.tbo_stream is not None
        ):
            local_tbo_ok = int(step_rows >= 16 and (step_rows % (2 * tp_sz) == 0))
            use_prefill_tbo = bool(self._sync_int_min([local_tbo_ok])[0])

        # ---- Branch A: DSpark active ----
        if self._dspark_active and self.proposer is not None:
            if self.proposer.draft.verifier == "serial" and any_spec:
                target_list, stats, examined = self.proposer.verify_serial(
                    runner=self.runner,
                    scheduler=self.scheduler,
                    plan=plan,
                    spans=spans,
                    ends=ends,
                    ids=ids,
                    positions=positions,
                    owners=owners,
                    allow_graph=allow_graph,
                    control_group=self.control_group,
                    dp_size=self.dp_size,
                )
                ev, dstats = self.proposer.finish_round(
                    runner=self.runner,
                    scheduler=self.scheduler,
                    req_to_slot=self.req_to_slot,
                    plan=plan,
                    spans=spans,
                    ends=ends,
                    positions=positions,
                    owners=owners,
                    target_tokens=target_list,
                    generators=self.generators,
                    commit_fn=self._commit,
                    control_group=self.control_group,
                    dp_size=self.dp_size,
                    observed=True,
                    examined=examined,
                    time_draft=self.time_draft,
                )
            else:
                owner_spans = {
                    owners[off]: (start, start + count)
                    for off, count, start in spans.values() if count > 0
                }
                batch = InputBatch(
                    ids=ids,
                    positions=positions,
                    owners=owners,
                    global_rows=step_rows,
                    decode=decode_mode,
                    sample_rows=sample_rows if not decode_mode else None,
                    owner_spans=owner_spans,
                    force_prefill_a2a=unequal_dp_eager,
                    use_prefill_tbo=use_prefill_tbo,
                )
                # Check if this pure-decode step can launch via zero-sync GPU async DSpark!
                can_launch_async_ds = False
                async_req_ids: list[str] = []
                async_k_cur = 0
                async_is_stoch = False
                async_uniform_params: SamplingParams | None = None
                if self.async_enabled and decode_mode and not self.time_draft:
                    if local_rows == 0:
                        local_ok = 1
                    else:
                        async_req_ids = list(spans.keys())
                        k_vals = [
                            len(plan.scheduled_spec_decode_tokens.get(rid, ()))
                            for rid in async_req_ids
                        ]
                        reqs_a = [self.scheduler.requests[rid] for rid in async_req_ids]
                        all_greedy = all(r.sampling_params.is_greedy for r in reqs_a)
                        all_unseeded_stoch = (
                            not all_greedy
                            and all(
                                (not r.sampling_params.is_greedy)
                                and self.generators.get(r.request_id) is None
                                for r in reqs_a
                            )
                        )
                        same_stoch = False
                        if all_unseeded_stoch:
                            p0 = reqs_a[0].sampling_params
                            same_stoch = all(
                                (
                                    r.sampling_params.temperature,
                                    r.sampling_params.top_k,
                                    r.sampling_params.top_p,
                                    r.sampling_params.min_p,
                                )
                                == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                                for r in reqs_a
                            )
                            if same_stoch:
                                async_uniform_params = p0
                        local_ok = int(
                            all(rid in ends for rid in async_req_ids)
                            and len(set(k_vals)) == 1
                            and local_rows <= self.proposer.draft.window
                            and len(async_req_ids) <= self.proposer.max_batch
                            and (all_greedy or same_stoch)
                        )
                        if local_ok:
                            async_k_cur = k_vals[0]
                            async_is_stoch = same_stoch
                    if bool(self._sync_int_min([local_ok])[0]):
                        can_launch_async_ds = True

                sampled_gpu, stats = self.runner.execute_step(
                    batch, allow_graph=allow_graph, sampling_metadata=None
                )

                if can_launch_async_ds:
                    width_a = self._sync_int_max([len(async_req_ids)])[0]
                    k_next_a = (
                        self.proposer.select_num_candidates(width_a) if width_a > 0 else 0
                    )
                    owners_gpu_a = torch.tensor(
                        [self.req_to_slot[rid] for rid in async_req_ids],
                        dtype=torch.long,
                        device=self.runner.device,
                    )
                    self.pending_dspark = self.proposer.launch_async_gpu_step(
                        runner=self.runner,
                        plan=plan,
                        ends=ends,
                        req_ids=async_req_ids,
                        owners_gpu=owners_gpu_a,
                        sampled_gpu=sampled_gpu,
                        hidden_states=self.runner.last_hidden(local_rows),
                        local_logits=self.runner.last_local_logits(local_rows),
                        k_cur=async_k_cur,
                        k_next=k_next_a,
                        width=width_a,
                        is_stochastic=async_is_stoch,
                        uniform_params=async_uniform_params,
                        step_stats=stats,
                        step_start=t0,
                    )
                    if proposal_ms:
                        stats["prev_proposal_wall_ms"] = proposal_ms
                    return events, stats

                # Fallback sync DSpark path (prefill / mixed / seeded / heterogeneous sampling params)
                need_greedy_ids = any(
                    self.scheduler.requests[k].sampling_params.is_greedy
                    for k in ends
                    if k in self.scheduler.requests
                )
                target_list = sampled_gpu.tolist() if need_greedy_ids else []
                hidden_states = self.runner.last_hidden(local_rows)
                ev, dstats = self.proposer.finish_round(
                    runner=self.runner,
                    scheduler=self.scheduler,
                    req_to_slot=self.req_to_slot,
                    plan=plan,
                    spans=spans,
                    ends=ends,
                    positions=positions,
                    owners=owners,
                    target_tokens=target_list,
                    generators=self.generators,
                    commit_fn=self._commit,
                    control_group=self.control_group,
                    dp_size=self.dp_size,
                    observed=False,
                    hidden_states=hidden_states,
                    time_draft=self.time_draft,
                )
            events.extend(ev)
            stats.update(dstats)
            if proposal_ms:
                stats["prev_proposal_wall_ms"] = proposal_ms
            stats["wall_ms"] = (time.perf_counter() - t0) * 1000.0
            return events, stats

        # ---- Branch B: Standard / AsyncScheduler execution ----
        sampling_meta = self._build_sampling_metadata(ends)
        owner_spans = {
            owners[off]: (start, start + count)
            for off, count, start in spans.values() if count > 0
        }
        batch = InputBatch(
            ids=ids,
            positions=positions,
            owners=owners,
            global_rows=step_rows,
            decode=decode_mode,
            sample_rows=sample_rows if not decode_mode else None,
            previous_rows=previous_rows,
            owner_spans=owner_spans,
            force_prefill_a2a=unequal_dp_eager,
            use_prefill_tbo=use_prefill_tbo,
        )
        sampled_gpu, stats = self.runner.execute_step(
            batch, allow_graph=allow_graph, sampling_metadata=sampling_meta
        )

        # Drain previous step AFTER launching the current GPU step!
        if self.pending is not None:
            self.overlapped_steps += 1
            ev_prev, _ = self._drain_pending()
            events.extend(ev_prev)

        # Decide whether to leave this decode step async for the next turn.
        leave_async = (
            self.async_enabled
            and decode_mode
            and bool(ends)
            and local_rows <= len(self.pinned_out)
        )
        if leave_async:
            host_slice = self.pinned_out[:local_rows]
            host_slice.copy_(sampled_gpu, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
            self.pending = PendingAsyncDecode(
                plan=plan,
                ends=ends,
                host_tokens=host_slice,
                ready=ready,
                step_stats=stats,
                step_start=t0,
            )
            return events, stats

        values = sampled_gpu.tolist()
        ev_now = self._commit(plan, ends, values)
        events.extend(ev_now)
        stats["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return events, stats

    def close(self) -> None:
        if self.proposer is not None:
            self.proposer.draft.release_graphs()
        self.runner.close()
        self._gc.restore()
