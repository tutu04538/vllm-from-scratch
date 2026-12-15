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
from ..sample.rejection_sampler import RejectionSampler, greedy_prefix, rejection_sample_prefix
from ..sample.sampler import prepare_probs, sample_from_logits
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
        self.pending_proposal: tuple[list[Any], torch.Tensor, torch.cuda.Event, float | None, dict[int, torch.Tensor] | None] | None = None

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
        eligible, host, ready, started, probs_map = self.pending_proposal
        self.pending_proposal = None
        ready.synchronize()
        proposal_ms = (time.perf_counter() - started) * 1000.0 if started is not None else 0.0
        guesses = host.tolist()
        for idx_req, (req, tokens) in enumerate(zip(eligible, guesses)):
            limit = max(
                0,
                min(
                    req.max_tokens - req.num_output_tokens - 1,
                    max_len - req.num_tokens - 1,
                ),
            )
            req.spec_token_ids = tokens[:limit]
            if probs_map is not None:
                if idx_req in probs_map and limit > 0:
                    self.draft_probs[req.request_id] = probs_map[idx_req][:limit]
                else:
                    self.draft_probs.pop(req.request_id, None)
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
        return self.rejection_sampler.verify_stochastic_request(
            runner.model.compute_logits,
            hidden_slice,
            candidates,
            draft_probs,
            params,
            generator,
            max_out,
            tp_group=get_tp_group(),
        )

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
                if dist.get_backend(control_group) == "nccl":
                    limit_t = limit_t.to(runner.device)
                dist.all_reduce(limit_t, op=dist.ReduceOp.MIN, group=control_group)
                shared_limit = int(limit_t.item())

        # Pre-batch all stochastic verifications into ONE lm_head + ONE TP all_gather + ONE TP broadcast!
        stoch_results: dict[str, list[int]] = {}
        stoch_items: list[tuple[str, int, int, list[int], torch.Tensor | None, SamplingParams, torch.Generator | None]] = []
        for key in spans:
            if key not in ends:
                continue
            candidates = plan.scheduled_spec_decode_tokens.get(key, [])
            first = ends[key] - len(candidates)
            req = scheduler.requests.get(key)
            params = req.sampling_params if req is not None else _GREEDY_PARAMS
            examined_count = len(candidates) if examined is None else examined.get(key, 0)
            if not params.is_greedy:
                if hidden_states is None:
                    raise RuntimeError("hidden_states required for stochastic DSpark verification")
                stoch_items.append((
                    key,
                    first,
                    examined_count,
                    candidates[:examined_count],
                    self.draft_probs.pop(key, None),
                    params,
                    generators.get(key),
                ))

        if stoch_items:
            tp = get_tp_group()
            device = runner.device
            slices = [hidden_states[f : f + ec + 1] for _, f, ec, _, _, _, _ in stoch_items]
            lengths = [ec + 1 for _, _, ec, _, _, _, _ in stoch_items]
            cat_hidden = slices[0] if len(slices) == 1 else torch.cat(slices, dim=0)
            all_logits = runner.model.compute_logits(cat_hidden)
            max_out = max_k + 1
            buf = torch.zeros((len(stoch_items), max_out + 1), dtype=torch.long, device=device)
            if tp.is_first_rank:
                # Fast path: single batched prepare_probs when all requests share SamplingParams
                p0 = stoch_items[0][5]
                same_params = all(
                    (it[5].temperature, it[5].top_k, it[5].top_p, it[5].min_p)
                    == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                    for it in stoch_items
                )
                all_probs = prepare_probs(all_logits, p0) if same_params else None
                all_unseeded = all(it[6] is None for it in stoch_items)
                if all_unseeded:
                    from ..sample.sampler import _fi_sampling

                    if all_probs is None:
                        prob_chunks = []
                        ro = 0
                        for idx_s, item in enumerate(stoch_items):
                            ln = lengths[idx_s]
                            prob_chunks.append(prepare_probs(all_logits[ro : ro + ln], item[5]))
                            ro += ln
                        all_probs = torch.cat(prob_chunks, dim=0)

                    B = len(stoch_items)
                    offsets_list: list[int] = []
                    k_lens_list: list[int] = []
                    has_spec_list: list[bool] = []
                    q_offsets_list: list[int] = []
                    q_chunks: list[torch.Tensor] = []
                    max_c = 0
                    ro = 0
                    qo = 0
                    for idx_s, (_k, _f, _ec, cands, q_probs, _p, _g) in enumerate(stoch_items):
                        offsets_list.append(ro)
                        ro += lengths[idx_s]
                        if cands and q_probs is not None:
                            kc = len(cands)
                            k_lens_list.append(kc)
                            has_spec_list.append(True)
                            q_offsets_list.append(qo)
                            q_chunks.append(q_probs[:kc].float())
                            qo += kc
                            if kc > max_c:
                                max_c = kc
                        else:
                            k_lens_list.append(0)
                            has_spec_list.append(False)
                            q_offsets_list.append(0)

                    offsets_t = torch.tensor(offsets_list, dtype=torch.long, pin_memory=True).to(device, non_blocking=True)
                    lengths_t = torch.tensor(lengths, dtype=torch.long, pin_memory=True).to(device, non_blocking=True)
                    if max_c == 0:
                        p_final = all_probs.index_select(0, offsets_t + lengths_t - 1)
                        if _fi_sampling is not None:
                            final_tok = _fi_sampling.sampling_from_probs(p_final).to(torch.long)
                        else:
                            final_tok = torch.multinomial(p_final, 1).squeeze(-1)
                        buf[:, 0] = 1
                        buf[:, 1] = final_tok
                    else:
                        cands_pad_cpu = torch.zeros((B, max_c), dtype=torch.long, pin_memory=True)
                        p_rows_cpu = torch.zeros((B, max_c), dtype=torch.long, pin_memory=True)
                        q_rows_cpu = torch.zeros((B, max_c), dtype=torch.long, pin_memory=True)
                        valid_cpu = torch.zeros((B, max_c), dtype=torch.bool, pin_memory=True)
                        for idx_s, (_k, _f, _ec, cands, q_probs, _p, _g) in enumerate(stoch_items):
                            kc = k_lens_list[idx_s]
                            if kc > 0:
                                cands_pad_cpu[idx_s, :kc] = torch.tensor(cands, dtype=torch.long)
                                ro_i = offsets_list[idx_s]
                                qo_i = q_offsets_list[idx_s]
                                for j in range(kc):
                                    p_rows_cpu[idx_s, j] = ro_i + j
                                    q_rows_cpu[idx_s, j] = qo_i + j
                                    valid_cpu[idx_s, j] = True
                        cands_pad = cands_pad_cpu.to(device, non_blocking=True)
                        p_rows = p_rows_cpu.to(device, non_blocking=True)
                        q_rows = q_rows_cpu.to(device, non_blocking=True)
                        valid_mask = valid_cpu.to(device, non_blocking=True)
                        k_lens_t = torch.tensor(k_lens_list, dtype=torch.long, pin_memory=True).to(device, non_blocking=True)
                        has_spec_t = torch.tensor(has_spec_list, dtype=torch.bool, pin_memory=True).to(device, non_blocking=True)
                        q_offsets_t = torch.tensor(q_offsets_list, dtype=torch.long, pin_memory=True).to(device, non_blocking=True)

                        q_cat = torch.cat(q_chunks, dim=0)
                        p_tok = all_probs[p_rows, cands_pad]
                        q_tok = q_cat[q_rows, cands_pad]
                        u = torch.rand((B, max_c), device=device, dtype=torch.float32)
                        accept = valid_mask & (u < (p_tok / q_tok.clamp_min(1e-12)).clamp_max(1.0))
                        prefix_ok = accept.to(torch.int32).cumprod(dim=1).to(torch.bool)
                        n_acc = prefix_ok.sum(dim=1)
                        is_rejected = has_spec_t & (n_acc < k_lens_t)

                        final_p_row = torch.where(has_spec_t, offsets_t + n_acc, offsets_t + lengths_t - 1)
                        p_final = all_probs.index_select(0, final_p_row)
                        q_rej_row = (q_offsets_t + n_acc.clamp_max(max_c - 1)).clamp_max(q_cat.size(0) - 1)
                        q_rej = q_cat.index_select(0, q_rej_row)
                        residual = (p_final - q_rej).clamp_min(0.0)
                        r_sum = residual.sum(dim=-1, keepdim=True)
                        use_res = is_rejected.unsqueeze(-1) & (r_sum > 1e-12)
                        sample_probs = torch.where(use_res, residual / r_sum.clamp_min(1e-12), p_final)
                        if _fi_sampling is not None:
                            final_tok = _fi_sampling.sampling_from_probs(sample_probs).to(torch.long)
                        else:
                            final_tok = torch.multinomial(sample_probs, 1).squeeze(-1)

                        buf[:, 0] = n_acc + 1
                        buf[:, 1 : 1 + max_c] = cands_pad
                        buf.scatter_(1, (n_acc + 1).unsqueeze(1), final_tok.unsqueeze(1))
                else:
                    row_off = 0
                    for idx_s, (key, _f, _ec, cands, q_probs, params, gen) in enumerate(stoch_items):
                        ln = lengths[idx_s]
                        if not cands or q_probs is None:
                            if all_probs is not None:
                                tok = torch.multinomial(
                                    all_probs[row_off + ln - 1 : row_off + ln], 1, generator=gen
                                )
                                res = [int(tok.item())]
                            else:
                                tok = sample_from_logits(
                                    all_logits[row_off + ln - 1 : row_off + ln], [params], [gen], tp_group=None
                                )
                                res = [int(tok[0].item())]
                        else:
                            k_c = len(cands)
                            p_slice = (
                                all_probs[row_off : row_off + ln]
                                if all_probs is not None
                                else prepare_probs(all_logits[row_off : row_off + ln], params)
                            )
                            u = torch.rand(k_c, device=device, dtype=torch.float32, generator=gen)
                            q_slice = q_probs[:k_c].float()
                            cand_t = torch.tensor(cands, device=device, dtype=torch.long)
                            p_tok = p_slice[:k_c].gather(1, cand_t.unsqueeze(1)).squeeze(1)
                            q_tok = q_slice.gather(1, cand_t.unsqueeze(1)).squeeze(1)
                            accept_mask = (u < (p_tok / q_tok.clamp_min(1e-12)).clamp_max(1.0)).tolist()
                            res = []
                            rejected_at = -1
                            for ci, ok in enumerate(accept_mask):
                                if ok:
                                    res.append(int(cands[ci]))
                                else:
                                    rejected_at = ci
                                    break
                            if rejected_at >= 0:
                                residual = (p_slice[rejected_at] - q_slice[rejected_at]).clamp_min(0.0)
                                r_sum = residual.sum()
                                dist_vec = (residual / r_sum) if float(r_sum.item()) > 1e-12 else p_slice[rejected_at]
                                corr = torch.multinomial(dist_vec.unsqueeze(0), 1, generator=gen)
                                res.append(int(corr.item()))
                            else:
                                bonus = torch.multinomial(p_slice[k_c : k_c + 1], 1, generator=gen)
                                res.append(int(bonus.item()))
                        buf[idx_s, 0] = len(res)
                        buf[idx_s, 1 : 1 + len(res)] = torch.tensor(res, dtype=torch.long, device=device)
                        row_off += ln
            if tp.world_size > 1:
                tp.broadcast(buf, src=0)
            buf_host = buf.tolist()
            for idx_s, item in enumerate(stoch_items):
                n_out = buf_host[idx_s][0]
                stoch_results[item[0]] = buf_host[idx_s][1 : 1 + n_out]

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
                    result = stoch_results[key]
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
        # Sliding-window block recycling is now handled by Scheduler's HybridKVCacheCoordinator.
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
            )
            if dist.get_backend(control_group) == "nccl":
                sync = sync.to(runner.device)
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

            probs_map: dict[int, torch.Tensor] | None = None
            if any_stoch:
                specs = [r.sampling_params for r in eligible] + [_GREEDY_PARAMS] * pad
                gens = [generators.get(k) for k in keys] + [None] * pad
                out_gpu, probs_map = self.draft.propose_stochastic(
                    owner_ids, anchor_ids, pos_ids, specs, gens, num_candidates=k_now
                )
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
                self.pending_proposal = (eligible, host, ready, started, probs_map)
            else:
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
                    if probs_map is not None:
                        if idx_req in probs_map and limit > 0:
                            self.draft_probs[req.request_id] = probs_map[idx_req][:limit]
                        else:
                            self.draft_probs.pop(req.request_id, None)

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
                shape = torch.tensor([len(source), int(prefill)], dtype=torch.int64)
                if dist.get_backend(control_group) == "nccl":
                    shape = shape.to(runner.device)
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
                stop = torch.tensor([int(len(next_rows) != len(groups))], dtype=torch.int64)
                if dist.get_backend(control_group) == "nccl":
                    stop = stop.to(runner.device)
                dist.all_reduce(stop, op=dist.ReduceOp.MAX, group=control_group)
                if int(stop.item()):
                    break
            elif len(next_rows) != len(groups):
                break
        return chosen, stats, examined
