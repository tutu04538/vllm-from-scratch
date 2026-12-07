"""Continuous greedy generation on the two request-owning TP4 replicas."""

from collections import deque

import torch
import torch.distributed as dist

from ..config import CacheConfig, SchedulerConfig
from ..core.kv_cache_manager import KVCacheManager
from ..core.sched.scheduler import Scheduler
from ..models.deepseek_v4.layout import DEFAULT_PREFILL_TOKEN_BUDGET, PAGE
from ..outputs import ModelRunnerOutput
from ..request import Request, RequestStatus
from ..sampling_params import SamplingParams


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
        self.scheduler = Scheduler(
            SchedulerConfig(
                max_num_seqs=max_requests,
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

    def submit(
        self, key, token_ids, *, max_tokens=32, ignore_eos=False, stop_token_ids=()
    ):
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
        removed = self.scheduler.finish_requests([key], RequestStatus.FINISHED_ABORTED)
        self._release(key)
        return bool(removed)

    def step(self, allow_graph=True):
        plan = self.scheduler.schedule()
        for key in plan.preempted_req_ids or ():
            self._release(key)
        ids, pos, owners, ends = [], [], [], {}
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
            ids.extend(req.all_token_ids[start : start + n])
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
        flags = torch.tensor(
            [len(ids), int(prefill)], device=self.runner.device, dtype=torch.int32
        )
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        width, mixed = flags.tolist()
        sched_info = {
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "free_pages": self.kv.num_free_blocks(),
            "owners": live,
        }
        if not width:
            return [], dict(done=True, **sched_info)
        sampled, info = self.runner.step(
            ids,
            pos,
            owners,
            rows=width,
            decode=not mixed,
            allow_graph=allow_graph,
            sample_rows=list(ends.values()) if mixed else None,
        )
        keys = list(plan.num_scheduled_tokens)
        chosen = sampled.tolist()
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
        return events, dict(done=False, **sched_info, **info)
