"""DSparkProposer mirroring `vllm/v1/spec_decode/` verification & proposal lifecycle.

Coordinates:
- Adaptive K selection (`select_num_candidates(active_reqs)`):
  - `adaptive_k=False`: fixed `num_speculative_tokens` (default 3)
  - `adaptive_k=True`: K=4 for `active <= 2` (bandwidth-bound ultra-low latency),
    K=3 for `3 <= active <= max_batch_per_replica` (exact TP4 alignment, zero SP padding)
- Deferred SWA/C4/C128 window retirement strictly up to the accepted prefix
- Lossless rejection sampling (`RejectionSampler`) for non-zero temperature
- Non-blocking pinned-memory greedy proposal copy overlapped with host work
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.distributed as dist

from ...config.speculative import SpeculativeConfig
from ...distributed.parallel_state import get_tp_group
from ...sampling_params import SamplingParams
from ..core.sched.output import SchedulerOutput
from ..sample.rejection_sampler import RejectionSampler, greedy_prefix
from ..worker.gpu.input_batch import InputBatch
from ..worker.gpu.model_runner import GPUModelRunner
from .dspark_model import DSparkDraftModel

_GREEDY_PARAMS = SamplingParams()


class DSparkProposer:
    """High-level DSpark proposer attached to `EngineCore`."""

    def __init__(
        self,
        draft_model: DSparkDraftModel,
        spec_config: SpeculativeConfig,
    ) -> None:
        self.draft = draft_model
        self.spec_config = spec_config
        self.rejection_sampler = RejectionSampler()
        self.draft_probs: dict[str, torch.Tensor] = {}
        self.pending_proposal: tuple[list[Any], torch.Tensor, torch.cuda.Event, float | None] | None = None

    @property
    def max_batch(self) -> int:
        return self.draft.max_batch

    @property
    def max_candidates(self) -> int:
        return self.draft.width if self.spec_config.adaptive_k else self.draft.candidates

    def select_num_candidates(self, active_reqs: int) -> int:
        """Select speculative depth K based on current replica batch size."""
        if not self.spec_config.adaptive_k:
            return self.draft.candidates
        if active_reqs <= 2:
            return min(self.draft.width, 4)
        return min(self.draft.width, 3)

    def materialize_pending(self, max_len: int) -> float:
        """Finish any non-blocking host copy of greedy proposals from the last step."""
        if self.pending_proposal is None:
            return 0.0
        eligible, host, ready, started = self.pending_proposal
        self.pending_proposal = None
        ready.synchronize()
        proposal_ms = (time.perf_counter() - started) * 1000.0 if started is not None else 0.0
        guesses = host.tolist()
        for req, tokens in zip(eligible, guesses):
            limit = max(
                0,
                min(
                    req.max_tokens - req.num_output_tokens - 1,
                    max_len - req.num_tokens - 1,
                ),
            )
            req.spec_token_ids = tokens[:limit]
        return proposal_ms

    def clear_request(self, req_id: str) -> None:
        self.draft_probs.pop(req_id, None)

    def _verify_stochastic_request(
        self,
        runner: GPUModelRunner,
        hidden_slice: torch.Tensor,
        candidates: list[int],
        draft_probs: torch.Tensor | None,
        params: SamplingParams,
        generator: torch.Generator | None,
        max_out: int,
    ) -> list[int]:
        tp = get_tp_group()
        device = runner.device
        target_logits = runner.model.compute_logits(hidden_slice)
        buf = torch.zeros(max_out + 1, dtype=torch.long, device=device)
        if tp.rank_in_group == 0:
            result = self.rejection_sampler.verify_request(
                target_logits,
                candidates,
                draft_probs,
                params,
                generator=generator,
            )
            buf[0] = len(result)
            buf[1 : 1 + len(result)] = torch.tensor(
                result, dtype=torch.long, device=device
            )
        if tp.world_size > 1:
            dist.broadcast(buf, src=tp.ranks[0], group=tp.device_group)
        n_out = int(buf[0].item())
        return buf[1 : 1 + n_out].tolist()

    def finish_round(
        self,
        *,
        runner: GPUModelRunner,
        scheduler,
        req_to_slot: dict[str, int],
        plan: SchedulerOutput,
        spans: dict[str, tuple[int, int, int]],
        ends: dict[str, int],
        positions: list[int],
        owners: list[int],
        target_tokens: list[int],
        generators: dict[str, torch.Generator | None],
        commit_fn,
        control_group=None,
        dp_size: int = 1,
        observed: bool = False,
        examined: dict[str, int] | None = None,
        align_prefix: bool = False,
        hidden_states: torch.Tensor | None = None,
        time_draft: bool = False,
    ) -> tuple[list[tuple[str, list[int], str | None]], dict[str, Any]]:
        outputs: dict[str, list[int]] = {}
        indices: list[int] = []
        retire: dict[int, tuple[int, int]] = {}
        proposed = 0
        accepted = 0
        max_k = self.max_candidates
        shared_limit = max_k + 1

        if align_prefix:
            for key, end in ends.items():
                candidates = plan.scheduled_spec_decode_tokens.get(key, [])
                shared_limit = min(
                    shared_limit,
                    len(
                        greedy_prefix(
                            target_tokens[end - len(candidates) : end + 1], candidates
                        )
                    ),
                )
            if dp_size > 1 and control_group is not None:
                limit_t = torch.tensor([shared_limit], dtype=torch.long)
                dist.all_reduce(limit_t, op=dist.ReduceOp.MIN, group=control_group)
                shared_limit = int(limit_t.item())

        for key, (offset, count, start) in spans.items():
            candidates = plan.scheduled_spec_decode_tokens.get(key, [])
            if key in ends:
                first = ends[key] - len(candidates)
                req = scheduler.requests.get(key)
                params = req.sampling_params if req is not None else _GREEDY_PARAMS
                examined_count = (
                    len(candidates) if examined is None else examined.get(key, 0)
                )
                if not params.is_greedy:
                    if hidden_states is None:
                        raise RuntimeError(
                            "hidden_states required for stochastic DSpark verification"
                        )
                    gen = generators.get(key)
                    q_probs = self.draft_probs.pop(key, None)
                    result = self._verify_stochastic_request(
                        runner,
                        hidden_states[first : first + examined_count + 1],
                        candidates[:examined_count],
                        q_probs,
                        params,
                        gen,
                        max_k + 1,
                    )
                else:
                    self.draft_probs.pop(key, None)
                    result = greedy_prefix(
                        target_tokens[first : first + examined_count + 1],
                        candidates[:examined_count],
                    )
                result = result[:shared_limit]
                outputs[key] = result
                proposed += (
                    len(candidates)
                    if examined is None
                    else min(len(candidates), len(result))
                )
                accepted += len(result) - 1
                count -= len(candidates) - (len(result) - 1)
            indices.extend(range(offset, offset + count))
            retire[owners[offset]] = (start, start + count)

        # Retire SWA/C4/C128 pages strictly through the accepted prefix.
        runner.block_tables.windows.retire(retire)
        if not observed:
            self.draft.observe(
                indices, [owners[i] for i in indices], [positions[i] for i in indices]
            )

        events = commit_fn(plan, ends, None, verified=outputs)

        eligible = [
            scheduler.requests[k] for k in outputs if k in scheduler.requests
        ]
        local_stoch = any(not r.sampling_params.is_greedy for r in eligible)
        if dp_size > 1 and control_group is not None:
            sync = torch.tensor(
                [len(eligible), int(local_stoch)],
                dtype=torch.int64,
                device=runner.device,
            )
            dist.all_reduce(sync, op=dist.ReduceOp.MAX, group=control_group)
            width, any_stoch = int(sync[0].item()), bool(sync[1].item())
        else:
            width, any_stoch = len(eligible), local_stoch

        proposal_ms = 0.0
        if width > 0:
            k_now = self.select_num_candidates(width)
            if time_draft:
                torch.cuda.synchronize(runner.device)
            started = time.perf_counter() if time_draft else None
            keys = [r.request_id for r in eligible]
            pad = width - len(keys)
            owner_ids = [req_to_slot[k] for k in keys] + [0] * pad
            anchor_ids = [r.all_token_ids[-1] for r in eligible] + [0] * pad
            pos_ids = [r.num_computed_tokens for r in eligible] + [0] * pad
            max_len = scheduler.max_model_len

            if any_stoch:
                specs = [r.sampling_params for r in eligible] + [_GREEDY_PARAMS] * pad
                gens = [generators.get(k) for k in keys] + [None] * pad
                out_gpu, probs_map = self.draft.propose_stochastic(
                    owner_ids, anchor_ids, pos_ids, specs, gens, num_candidates=k_now
                )
                guesses = out_gpu.tolist()
                if started is not None:
                    proposal_ms = (time.perf_counter() - started) * 1000.0
                for idx_req, (req, tokens) in enumerate(zip(eligible, guesses)):
                    limit = max(
                        0,
                        min(
                            req.max_tokens - req.num_output_tokens - 1,
                            max_len - req.num_tokens - 1,
                        ),
                    )
                    req.spec_token_ids = tokens[:limit]
                    if idx_req in probs_map and limit > 0:
                        self.draft_probs[req.request_id] = probs_map[idx_req][:limit]
                    else:
                        self.draft_probs.pop(req.request_id, None)
            else:
                out_gpu = self.draft.propose(
                    owner_ids, anchor_ids, pos_ids, num_candidates=k_now
                )
                if (
                    self.draft.propose_host is not None
                    and width <= len(self.draft.propose_host)
                ):
                    host = self.draft.propose_host[:width, :k_now]
                    host.copy_(out_gpu, non_blocking=True)
                    ready = torch.cuda.Event()
                    ready.record()
                    self.pending_proposal = (eligible, host, ready, started)
                else:
                    guesses = out_gpu.tolist()
                    if started is not None:
                        proposal_ms = (time.perf_counter() - started) * 1000.0
                    for req, tokens in zip(eligible, guesses):
                        limit = max(
                            0,
                            min(
                                req.max_tokens - req.num_output_tokens - 1,
                                max_len - req.num_tokens - 1,
                            ),
                        )
                        req.spec_token_ids = tokens[:limit]

        return events, {
            "draft_verified": proposed,
            "draft_accepted": accepted,
            "proposal_wall_ms": proposal_ms,
        }

    def verify_serial(
        self,
        *,
        runner: GPUModelRunner,
        scheduler,
        plan: SchedulerOutput,
        spans: dict[str, tuple[int, int, int]],
        ends: dict[str, int],
        ids: list[int],
        positions: list[int],
        owners: list[int],
        allow_graph: bool,
        control_group=None,
        dp_size: int = 1,
    ) -> tuple[list[int], dict[str, Any], dict[str, int]]:
        chosen = [0] * len(ids)
        next_rows: dict[str, int] = {}
        examined: dict[str, int] = {}
        stats: dict[str, Any] = {}
        candidates = plan.scheduled_spec_decode_tokens
        for depth in range(self.max_candidates + 1):
            if depth == 0:
                groups = {
                    k: list(range(o, o + n - len(candidates.get(k, []))))
                    for k, (o, n, _) in spans.items()
                }
            else:
                groups = {k: [i] for k, i in next_rows.items()}
            source = [i for g in groups.values() for i in g]
            prefill = any(
                len(g) > 1 or positions[g[0]] < scheduler.requests[k].num_prompt_tokens
                for k, g in groups.items()
            )
            if dp_size > 1 and control_group is not None:
                shape = torch.tensor(
                    [len(source), int(prefill)], dtype=torch.int64, device=runner.device
                )
                dist.all_reduce(shape, op=dist.ReduceOp.MAX, group=control_group)
                width, mixed = int(shape[0].item()), bool(shape[1].item())
            else:
                width, mixed = len(source), prefill
            if not width:
                break
            index = {i: j for j, i in enumerate(source)}
            sample = (
                [index[g[-1]] for k, g in groups.items() if k in ends]
                if mixed
                else None
            )
            batch = InputBatch(
                ids=[ids[i] for i in source],
                positions=[positions[i] for i in source],
                owners=[owners[i] for i in source],
                global_rows=width,
                decode=not mixed,
                sample_rows=sample,
            )
            result, stats = runner.execute_step(batch, allow_graph=allow_graph)
            values = result.tolist()
            self.draft.observe(
                range(len(source)),
                [owners[i] for i in source],
                [positions[i] for i in source],
            )
            next_rows = {}
            for key, g in groups.items():
                if key not in ends:
                    continue
                i = g[-1]
                chosen[i] = values[index[i]]
                examined[key] = depth
                if (
                    depth < len(candidates.get(key, []))
                    and chosen[i] == candidates[key][depth]
                ):
                    next_rows[key] = i + 1
            if dp_size > 1 and control_group is not None:
                stop = torch.tensor(
                    [int(len(next_rows) != len(groups))],
                    dtype=torch.int64,
                    device=runner.device,
                )
                dist.all_reduce(stop, op=dist.ReduceOp.MAX, group=control_group)
                if int(stop.item()):
                    break
            elif len(next_rows) != len(groups):
                break
        return chosen, stats, examined
