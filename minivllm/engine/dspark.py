"""Commit a verified greedy prefix before retiring physical compressor pages."""
import time

import torch
import torch.distributed as dist


from ..core.sched.async_scheduler import AsyncScheduler
from ..core.sched.scheduler import Scheduler


class DSparkScheduler(AsyncScheduler):
    """Keep one request queue and page pool across synchronous verification and ordinary decode."""

    def _update_after_schedule(self, plan):
        if self.overlap:
            return super()._update_after_schedule(plan)
        return Scheduler._update_after_schedule(self, plan)

    def _update_request_with_output(self, request, new_token_ids, *, is_stale=False):
        if self.overlap:
            return super()._update_request_with_output(request, new_token_ids, is_stale=is_stale)
        return Scheduler._update_request_with_output(self, request, new_token_ids, is_stale=is_stale)


def greedy_prefix(target, candidates):
    for i, token in enumerate(candidates):
        if token != target[i]:
            return target[:i + 1]
    return target[:len(candidates) + 1]


def finish_round(engine, plan, spans, ends, positions, owners, target, observed=False, examined=None, align_prefix=False):
    runner, draft = engine.runner, engine.draft
    outputs = {}
    indices = []
    retire = {}
    proposed = accepted = 0
    shared_limit = draft.candidates + 1
    if align_prefix:
        # Different accepted lengths otherwise change which EP partners take
        # part in the next target step, including their BF16 reduction order.
        for key, end in ends.items():
            candidates = plan.scheduled_spec_decode_tokens.get(key, ())
            shared_limit = min(shared_limit, len(greedy_prefix(target[end-len(candidates):end+1], candidates)))
        limit = torch.tensor([shared_limit], dtype=torch.long)
        dist.all_reduce(limit, op=dist.ReduceOp.MIN, group=engine.control_group)
        shared_limit = limit.item()
    for key, (offset, count, start) in spans.items():
        candidates = plan.scheduled_spec_decode_tokens.get(key, ())
        if key in ends:
            first = ends[key] - len(candidates)
            examined_count = len(candidates) if examined is None else examined.get(key, 0)
            result = greedy_prefix(target[first:first + examined_count + 1], candidates[:examined_count])
            result = result[:shared_limit]
            outputs[key] = result
            proposed += len(candidates) if examined is None else min(len(candidates), len(result))
            accepted += len(result) - 1
            count -= len(candidates) - (len(result) - 1)
        indices.extend(range(offset, offset + count))
        retire[owners[offset]] = (start, start + count)
    # Future target slots stay unreachable until overwritten at the same
    # absolute position. Retire SWA/C4/C128 only through the accepted prefix.
    runner.cache_tables.retire(retire)
    if not observed:
        draft.observe(indices, [owners[i] for i in indices], [positions[i] for i in indices])
    events = engine._commit(plan, ends, None, verified=outputs)
    eligible = [engine.scheduler.requests[k] for k in outputs if k in engine.scheduler.requests]
    work = torch.tensor(
        [len(engine.scheduler.running), len(eligible)],
        dtype=torch.int64,
        device=runner.device,
    )
    dist.all_reduce(work, op=dist.ReduceOp.MAX)
    active, width = work.tolist()
    proposal_ms = engine._last_proposal_ms
    engine._last_proposal_ms = None
    if 0 < width and active <= draft.max_batch:
        started = time.perf_counter() if engine.time_draft else None
        keys = [req.request_id for req in eligible]
        pad = width - len(keys)
        out_gpu = draft.propose(
            [engine.rows[k] for k in keys] + [0] * pad,
            [r.all_token_ids[-1] for r in eligible] + [0] * pad,
            [r.num_computed_tokens for r in eligible] + [0] * pad,
        )
        if draft.propose_host is not None and width <= len(draft.propose_host):
            host = draft.propose_host[:width]
            host.copy_(out_gpu, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
            engine.pending_proposal = (eligible, host, ready, started)
        else:
            guesses = out_gpu.tolist()
            if started is not None:
                proposal_ms = (time.perf_counter() - started) * 1000
            for req, tokens in zip(eligible, guesses):
                limit = min(req.max_tokens - req.num_output_tokens - 1,
                            engine.max_len - req.num_tokens - 1)
                req.spec_token_ids = tokens[:max(0, limit)]
    return events, {"draft_verified": proposed, "draft_accepted": accepted, "proposal_wall_ms": proposal_ms}


def verify_serial(engine, plan, spans, ends, ids, positions, owners, allow_graph):
    """Use the ordinary single-position target graph at each verification depth."""
    runner = engine.runner
    chosen = [0] * len(ids)
    next_rows = {}
    examined = {}
    stats = {}
    candidates = plan.scheduled_spec_decode_tokens
    for depth in range(engine.draft.candidates + 1):
        if depth == 0:
            groups = {k: list(range(o, o+n-len(candidates.get(k, ())))) for k, (o,n,_) in spans.items()}
        else:
            groups = {k: [i] for k, i in next_rows.items()}
        source = [i for group in groups.values() for i in group]
        prefill = any(len(group) > 1 or positions[group[0]] < engine.scheduler.requests[k].num_prompt_tokens
                      for k, group in groups.items())
        shape = torch.tensor([len(source), int(prefill)], dtype=torch.int64)
        dist.all_reduce(shape, op=dist.ReduceOp.MAX, group=engine.control_group)
        width, mixed = shape.tolist()
        if not width:
            break
        index = {i:j for j,i in enumerate(source)}
        sample = [index[g[-1]] for k,g in groups.items() if k in ends] if mixed else None
        result, stats = runner.step([ids[i] for i in source], [positions[i] for i in source],
                                    [owners[i] for i in source], rows=width, decode=not mixed,
                                    allow_graph=allow_graph, sample_rows=sample)
        values = result.tolist()
        # Every input here is confirmed by the preceding target step.
        engine.draft.observe(range(len(source)), [owners[i] for i in source], [positions[i] for i in source])
        next_rows = {}
        for key, g in groups.items():
            if key not in ends:
                continue
            i = g[-1]
            chosen[i] = values[index[i]]
            examined[key] = depth
            if depth < len(candidates.get(key, ())) and chosen[i] == candidates[key][depth]:
                next_rows[key] = i+1
        # Keep both EP partners on the same ordinary-decode iteration. When
        # any request rejects (or reaches its limit), all peers end the round.
        stop = torch.tensor([int(len(next_rows) != len(groups))], dtype=torch.int64)
        dist.all_reduce(stop, op=dist.ReduceOp.MAX, group=engine.control_group)
        if stop.item():
            break
    return chosen, stats, examined
