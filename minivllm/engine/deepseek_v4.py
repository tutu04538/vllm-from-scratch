"""Continuous greedy generation on the two request-owning TP4 replicas."""

import gc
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
            dist.new_group(backend="gloo") if async_scheduling else None
        )
        self.pending = None
        self.ready_events = []
        self.overlapped_steps = 0
        schedule_type = AsyncScheduler if async_scheduling else Scheduler
        self.scheduler = schedule_type(
            SchedulerConfig(
                max_num_seqs=max_requests,
                async_scheduling=async_scheduling,
                max_num_batched_tokens=token_budget,
                scheduler_reserve_full_isl=reserve_full_isl,
            ),
            self.kv,
            self.max_len,
            use_v2_model_runner=True,
        )
        self.free_rows = deque(range(1, max_requests + 1))
        self.rows = {}
        self.pages = {}
        self.freeze_gc = freeze_gc
        if freeze_gc:
            _worker_gc.acquire()

    def submit(
        self, key, token_ids, *, max_tokens=32, ignore_eos=False, stop_token_ids=()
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
        params = SamplingParams(
            temperature=0,
            max_tokens=max_tokens,
            ignore_eos=ignore_eos,
            eos_token_id=self.runner.model.config["eos_token_id"],
            stop_token_ids=list(stop_token_ids),
        )
        self.scheduler.add_request(Request(key, token_ids, params))

    def _release(self, key):
        if key in self.rows:
            owner = self.rows.pop(key)
            self.runner.cache_tables.release_owner(owner)
            self.free_rows.appendleft(owner)
        self.pages.pop(key, None)

    def cancel(self, key):
        self._flush_pending()
        self.ready_events = [e for e in self.ready_events if e["request_id"] != key]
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
            self._flush_pending()
            if self.control_group is not None:
                dist.destroy_process_group(self.control_group)
                self.control_group = None
        finally:
            if self.freeze_gc:
                _worker_gc.release()
                self.freeze_gc = False

    def step(self, allow_graph=True):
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
            if previous is not None and start == req.num_tokens:
                # The scheduler reserved this token. Its actual ID is in the
                # previous replay's sample buffer, at that plan's request row.
                assert n == 1
                previous_rows[len(ids)] = previous.sample_rows[key]
                ids.append(0)
            else:
                ids.extend(req.all_token_ids[start : start + n])
            at_limit |= (
                req.num_output_tokens + req.num_output_placeholders >= req.max_tokens
                or start + n + 1 >= self.max_len
            )
            pos.extend(range(start, start + n))
            owners.extend([self.rows[key]] * n)
            if not req.is_prefill_chunk:
                ends[key] = len(ids) - 1
            prefill |= n != 1 or start < req.num_prompt_tokens
            live[key] = {
                "row": self.rows[key],
                "start": start,
                "count": n,
                "pages": pages,
            }
        self.runner.tables.apply_staged_writes()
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
            flags = torch.tensor([
                len(ids), int(prefill), int(at_limit or partial),
                int(bool(self.ready_events) or previous is not None),
            ])
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.control_group)
            width, mixed, last, deliver = flags.tolist()
            defer = allow_graph and not mixed and not last
        sched_info = {
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "free_pages": self.kv.num_free_blocks(),
            "owners": live,
        }
        if not width:
            self._flush_pending()
            events, self.ready_events = self.ready_events, []
            return events, dict(done=not deliver, **sched_info)
        sampled, info = self.runner.step(
            ids,
            pos,
            owners,
            rows=width,
            decode=not mixed,
            allow_graph=allow_graph,
            sample_rows=list(ends.values()) if mixed else None,
            previous_rows=previous_rows,
        )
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

    def _commit(self, plan, ends, chosen):
        keys = list(plan.num_scheduled_tokens)
        outputs = ModelRunnerOutput(
            keys,
            {key: i for i, key in enumerate(keys)},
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
