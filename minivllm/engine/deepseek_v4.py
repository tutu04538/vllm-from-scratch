"""Continuous greedy generation on the two request-owning TP4 replicas."""

import gc
import time
from collections import deque
from dataclasses import dataclass
from threading import Lock

import torch
import torch.distributed as dist

from ..config import CacheConfig, SchedulerConfig
from ..core.kv_cache_manager import KVCacheManager
from ..core.sched.async_scheduler import AsyncScheduler
from ..core.sched.output import SchedulerOutput
from ..core.sched.scheduler import Scheduler
from ..models.deepseek_v4.layout import DEFAULT_PREFILL_TOKEN_BUDGET, PAGE
from ..outputs import ModelRunnerOutput
from ..request import Request, RequestStatus
from ..models.deepseek_v4.sampler import SamplingSpec
from ..sampling_params import SamplingParams


DEFAULT_ASYNC_SCHEDULING = True
DEFAULT_FREEZE_GC = True


class _WorkerGC:
    """Share a process-wide frozen generation across live DSV4 engines."""

    def __init__(self):
        self.users = 0
        self.owns_freeze = False
        self.lock = Lock()

    def acquire(self):
        with self.lock:
            if self.users == 0 and not gc.get_freeze_count():
                gc.collect()
                gc.freeze()
                self.owns_freeze = True
            self.users += 1

    def release(self):
        with self.lock:
            self.users -= 1
            if self.users == 0 and self.owns_freeze:
                gc.unfreeze()
                self.owns_freeze = False


_worker_gc = _WorkerGC()


@dataclass
class PendingDecode:
    plan: SchedulerOutput
    sample_rows: dict[str, int]
    tokens: torch.Tensor
    ready: torch.cuda.Event


class DeepseekV4Engine:
    """Each rank submits its replica's ordered arrivals and calls step in lockstep."""

    def __init__(
        self,
        runner,
        num_blocks,
        max_requests=128,
        token_budget=DEFAULT_PREFILL_TOKEN_BUDGET,
        *,
        reserve_full_isl=True,
        async_scheduling=DEFAULT_ASYNC_SCHEDULING,
        freeze_gc=DEFAULT_FREEZE_GC,
    ):
        self.runner = runner
        self.draft = getattr(runner.model, "draft", None)
        self.configured_draft = self.draft
        self.wants_async = async_scheduling
        self.new_arrivals = set()
        self.time_draft = False
        self.pending_proposal = None
        self._last_proposal_ms = None
        if (
            not 0 < token_budget <= len(runner.owners)
            or not 0 < max_requests < runner.tables.max_num_reqs
        ):
            raise ValueError("scheduler does not fit the V2 input buffers")
        if num_blocks != runner.model.layout.blocks:
            raise ValueError("scheduler and model must share a physical page capacity")
        self.max_len = min(runner.model.max_len, (num_blocks - 1) * PAGE)
        self.kv = KVCacheManager(
            CacheConfig(block_size=PAGE, num_gpu_blocks=num_blocks),
            self.max_len,
            reserve_null_block=True,
        )
        self.control_group = (
            dist.new_group(backend="gloo") if async_scheduling or self.draft else None
        )
        self.pending = None
        self.ready_events = []
        self.overlapped_steps = 0
        self.scheduler_options = dict(
            max_num_seqs=max_requests, max_num_batched_tokens=token_budget,
            scheduler_reserve_full_isl=reserve_full_isl,
        )
        self.scheduler = self._new_scheduler()
        self.free_rows = deque(range(1, max_requests + 1))
        self.rows = {}
        self.pages = {}
        self.sampling_specs = {}
        self.generators = {}
        self.draft_probs = {}
        self.freeze_gc = freeze_gc
        if freeze_gc:
            _worker_gc.acquire()

    def _new_scheduler(self):
        asynchronous = self.wants_async and self.draft is None
        cls = AsyncScheduler if asynchronous else Scheduler
        if self.configured_draft is not None:
            from .dspark import DSparkScheduler
            cls = DSparkScheduler
        scheduler = cls(
            SchedulerConfig(async_scheduling=asynchronous, **self.scheduler_options),
            self.kv, self.max_len, use_v2_model_runner=True,
        )
        if self.configured_draft is not None:
            scheduler.overlap = asynchronous
            self.runner.defer_retirement = self.draft is not None
            if self.draft is not None:
                # The draft owns a separate sliding window and uses no lookahead pages.
                scheduler.num_spec_tokens = self.draft.candidates
        return scheduler

    def _flush_proposal(self):
        if self.pending_proposal is None:
            return
        eligible, host, ready, started = self.pending_proposal
        self.pending_proposal = None
        ready.synchronize()
        guesses = host.tolist()
        if started is not None:
            self._last_proposal_ms = (time.perf_counter() - started) * 1000
        if self.draft is None:
            return
        for req, tokens in zip(eligible, guesses):
            if req.request_id not in self.scheduler.requests:
                continue
            limit = min(
                req.max_tokens - req.num_output_tokens - 1,
                self.max_len - req.num_tokens - 1,
            )
            req.spec_token_ids = tokens[: max(0, limit)]

    def _select_admission_mode(self):
        # Select at a drained boundary. Never migrate computed rows or pending
        # CUDA work between the normal async and the verifying scheduler.
        self._flush_proposal()
        outstanding = len(self.scheduler.requests) - len(self.new_arrivals)
        busy = outstanding or self.pending is not None or bool(self.ready_events)
        if self.draft is not None and self.control_group is not None:
            state = torch.tensor(
                [int(bool(busy)), len(self.scheduler.requests)],
                dtype=torch.int32,
                device=self.runner.device,
            )
            dist.all_reduce(state, op=dist.ReduceOp.MAX)
        else:
            state = torch.tensor([int(bool(busy)), len(self.scheduler.requests)], dtype=torch.int32)
            dist.all_reduce(state, op=dist.ReduceOp.MAX, group=self.control_group)
        self.new_arrivals.clear()
        busy, width = state.tolist()
        if not width:
            return
        selected = self.configured_draft if width <= self.configured_draft.max_batch else None
        if selected is self.draft or (selected is not None and busy):
            return
        # A burst can follow the first prompt almost immediately. Discard only
        # the unverified suggestions; sync verification has already settled all
        # accepted tokens and page ownership. No live state is moved.
        for req in self.scheduler.requests.values():
            req.spec_token_ids = []
        self.draft_probs.clear()
        self.draft = selected
        self.scheduler.overlap = selected is None and self.wants_async
        self.scheduler.num_spec_tokens = selected.candidates if selected else 0
        self.runner.defer_retirement = selected is not None

    def submit(
        self,
        key,
        token_ids,
        *,
        max_tokens=32,
        ignore_eos=False,
        stop_token_ids=(),
        temperature=0.0,
        top_k=-1,
        top_p=1.0,
        min_p=0.0,
        seed=None,
    ):
        self._flush_pending()
        if key in self.scheduler.requests:
            raise ValueError(f"active request ID {key!r}")
        if not token_ids or len(token_ids) >= self.max_len or max_tokens < 1:
            raise ValueError(
                "prompt or output budget is outside this runner's capacity"
            )
        if any(
            type(t) is not int or not 0 <= t < self.runner.model.config["vocab_size"]
            for t in token_ids
        ):
            raise ValueError("token ID outside vocabulary")
        spec = SamplingSpec(
            temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p, seed=seed
        )
        params = SamplingParams(
            temperature=spec.temperature,
            top_k=spec.top_k,
            top_p=spec.top_p,
            min_p=spec.min_p,
            seed=spec.seed,
            max_tokens=max_tokens,
            ignore_eos=ignore_eos,
            eos_token_id=self.runner.model.config["eos_token_id"],
            stop_token_ids=list(stop_token_ids),
        )
        self.sampling_specs[key] = spec
        if seed is not None and self.runner.model.parallel.shard == 0:
            gen = torch.Generator(device=self.runner.device)
            gen.manual_seed(int(seed))
            self.generators[key] = gen
        else:
            self.generators[key] = None
        self.scheduler.add_request(Request(key, token_ids, params))
        if self.configured_draft is not None:
            self.new_arrivals.add(key)

    def _release(self, key):
        if key in self.rows:
            owner = self.rows.pop(key)
            self.runner.cache_tables.release_owner(owner)
            self.free_rows.appendleft(owner)
        self.pages.pop(key, None)
        self.sampling_specs.pop(key, None)
        self.generators.pop(key, None)
        self.draft_probs.pop(key, None)

    def cancel(self, key):
        self._flush_pending()
        self.ready_events = [e for e in self.ready_events if e["request_id"] != key]
        self.new_arrivals.discard(key)
        removed = self.scheduler.finish_requests([key], RequestStatus.FINISHED_ABORTED)
        self._release(key)
        return bool(removed)

    def _flush_pending(self):
        if self.pending is not None:
            batch = self.pending
            batch.ready.synchronize()
            self.ready_events.extend(
                self._commit(batch.plan, batch.sample_rows, batch.tokens.tolist())
            )
            self.pending = None

    def close(self):
        try:
            self._flush_proposal()
            self._flush_pending()
            if self.control_group is not None:
                dist.destroy_process_group(self.control_group)
                self.control_group = None
        finally:
            if self.freeze_gc:
                _worker_gc.release()
                self.freeze_gc = False

    def step(self, allow_graph=True):
        if self.configured_draft is not None:
            self._select_admission_mode()
        # A waiting request can be admitted or a running request preempted.
        # Settle the old plan before changing local ownership in either case.
        if self.pending is not None and (
            self.scheduler.waiting
            or self.kv.num_free_blocks() < len(self.scheduler.running)
        ):
            self._flush_pending()
        previous = self.pending
        plan = self.scheduler.schedule()
        for key in plan.preempted_req_ids or ():
            self._release(key)
        ids, pos, owners, ends = [], [], [], {}
        spans = {}
        previous_rows = {} if self.control_group is not None else None
        at_limit = False
        prefill = False
        live = {}
        for key, n in plan.num_scheduled_tokens.items():
            req = self.scheduler.requests[key]
            start = req.num_computed_tokens - n
            if key not in self.rows:
                self.rows[key] = self.free_rows.popleft()
            pages = tuple(self.kv.get_blocks(key).get_block_ids()[0])
            if self.pages.get(key) != pages:
                self.runner.tables.append_block_ids(
                    self.rows[key], (list(pages),), overwrite=True
                )
                self.pages[key] = pages
            offset = len(ids)
            spans[key] = (offset, n, start)
            if previous is not None and start == req.num_tokens:
                # The scheduler reserved this token. Its actual ID is in the
                # previous replay's sample buffer, at that plan's request row.
                assert n == 1
                previous_rows[len(ids)] = previous.sample_rows[key]
                ids.append(0)
            else:
                ids.extend(req.all_token_ids[start : start + n])
                if self.draft:
                    ids.extend(plan.scheduled_spec_decode_tokens.get(key, ()))
            at_limit |= (
                req.num_output_tokens + req.num_output_placeholders >= req.max_tokens
                or start + n + 1 >= self.max_len
            )
            pos.extend(range(start, start + n))
            owners.extend([self.rows[key]] * n)
            if not req.is_prefill_chunk:
                ends[key] = len(ids) - 1
            prefill |= (n != 1 and key not in plan.scheduled_spec_decode_tokens) or start < req.num_prompt_tokens
            live[key] = {
                "row": self.rows[key],
                "start": start,
                "count": n,
                "pages": pages,
            }
        self.runner.tables.apply_staged_writes()
        serial = False
        local_has_stoch = any(
            not self.sampling_specs.get(k, SamplingSpec()).is_greedy for k in ends
        )
        if self.control_group is None:
            flags = torch.tensor(
                [len(ids), int(prefill)], device=self.runner.device, dtype=torch.int32
            )
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            width, mixed = flags.tolist()
            defer = deliver = False
        else:
            # With a small token budget an unscheduled running request may
            # still have a multi-page prefill ahead of it. Drain at this
            # boundary, as the next plan can preempt and reuse its pages.
            partial = len(plan.num_scheduled_tokens) != len(self.scheduler.running)
            if self.draft:
                flags = torch.tensor(
                    [
                        len(ids),
                        int(prefill),
                        int(at_limit or partial),
                        int(bool(self.ready_events) or previous is not None),
                        int(bool(plan.scheduled_spec_decode_tokens)),
                        int(local_has_stoch),
                    ],
                    dtype=torch.int64,
                    device=self.runner.device,
                )
                dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            else:
                flags = torch.tensor([
                    len(ids), int(prefill), int(at_limit or partial),
                    int(bool(self.ready_events) or previous is not None),
                ])
                dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.control_group)
            width, mixed, last, deliver, *extra = flags.tolist()
            has_candidates = bool(extra and extra[0])
            any_stoch_draft = bool(extra and len(extra) > 1 and extra[1])
            serial = has_candidates and self.draft.verifier == "serial" and not any_stoch_draft
            defer = self.wants_async and self.draft is None and allow_graph and not mixed and not last
        sched_info = {
            "dspark_active": self.draft is not None,
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "free_pages": self.kv.num_free_blocks(),
            "owners": live,
        }
        if not width:
            self._flush_pending()
            events, self.ready_events = self.ready_events, []
            return events, dict(done=not deliver, **sched_info)
        sample_rows = list(ends.values()) if mixed else None
        if self.draft and mixed:
            for key, candidates in plan.scheduled_spec_decode_tokens.items():
                sample_rows.extend(range(ends[key] - len(candidates), ends[key]))
        timed = time.perf_counter() if self.time_draft else None
        if serial:
            from .dspark import finish_round, verify_serial
            chosen, info, examined = verify_serial(self, plan, spans, ends, ids, pos, owners, allow_graph)
            verify_ms = (time.perf_counter() - timed) * 1000 if timed is not None else None
            events, stats = finish_round(self, plan, spans, ends, pos, owners, chosen, observed=True, examined=examined)
            stats["verify_wall_ms"] = verify_ms
            return events, dict(done=False, **sched_info, **info, **stats)
        sampling_specs = None
        if not self.draft:
            stoch_rows = {
                ends[k]: (self.sampling_specs[k], self.generators.get(k))
                for k in ends
                if k in self.sampling_specs and not self.sampling_specs[k].is_greedy
            }
            if stoch_rows:
                sampling_specs = stoch_rows
        sampled, info = self.runner.step(
            ids,
            pos,
            owners,
            rows=width,
            decode=not mixed,
            allow_graph=allow_graph,
            sample_rows=sample_rows,
            previous_rows=previous_rows,
            sampling_specs=sampling_specs,
        )
        if self.draft:
            from .dspark import finish_round
            chosen = sampled.tolist()
            verify_ms = (time.perf_counter() - timed) * 1000 if timed is not None else None
            hidden_states = self.runner.last_hidden(len(ids)) if local_has_stoch else None
            events, stats = finish_round(
                self, plan, spans, ends, pos, owners, chosen, hidden_states=hidden_states
            )
            stats["verify_wall_ms"] = verify_ms
            return events, dict(done=False, **sched_info, **info, **stats)
        if defer:
            host = torch.empty(sampled.shape, dtype=sampled.dtype, pin_memory=True)
            host.copy_(sampled, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
            current = PendingDecode(plan, ends, host, ready)
        else:
            current = None
        if previous is not None:
            self.overlapped_steps += 1
        # The new forward is already on the same CUDA stream. Fetching
        # the older D2H copy therefore does not wait for the new replay.
        self._flush_pending()
        events, self.ready_events = self.ready_events, []
        if current is None:
            events.extend(self._commit(plan, ends, sampled.tolist()))
        else:
            # An EOS/stop may retire an owner also used by this lookahead
            # step. Fence that last use before another call can reuse pages.
            if any(e["finish_reason"] and e["request_id"] in ends for e in events):
                current.ready.synchronize()
            self.pending = current
        return events, dict(done=False, **sched_info, **info)

    def _commit(self, plan, ends, chosen, verified=None):
        keys = list(plan.num_scheduled_tokens)
        outputs = ModelRunnerOutput(
            keys,
            {key: i for i, key in enumerate(keys)},
            [verified.get(key, []) for key in keys] if verified is not None else
            [[chosen[ends[key]]] if key in ends else [] for key in keys],
        )
        updated = self.scheduler.update_from_output(plan, outputs)
        events = []
        for o in updated.outputs:
            reason = None if o.finish_reason is None else o.finish_reason.name.lower()
            if o.new_token_ids or reason:
                events.append(
                    {
                        "request_id": o.request_id,
                        "token_ids": list(o.new_token_ids),
                        "finish_reason": reason,
                    }
                )
        for key in updated.finished_requests:
            self._release(key)
        return events
