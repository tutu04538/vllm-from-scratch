"""DSparkProposer mirroring `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`
and `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`.

Aligned with vLLM V1 defaults:
- Unified single-graph drafting (`draft_sample_method = "greedy"`): one CUDA Graph
  serves both Greedy (`T=0`) and Stochastic (`T>0`) requests with zero `draft_probs`
  memory and zero graph-external TP full-vocab gathers.
- Exact lossless GPU one-hot rejection sampling (`accept prob = p(d)`, residual
  `p(x) * 1[x != d] / (1 - p(d))`) — 100% mathematically exact target distribution.
- Adaptive K (`K=4` for `active <= 2`, `K=3` for `3 <= active <= max_batch`).
- GPU-side Async DSpark double-step overlap (`PendingDSparkStep` + `launch_async_gpu_step`
  + `drain_async_gpu_step`) eliminating CPU-GPU synchronization stalls on steady-state decode.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from ...config.speculative import SpeculativeConfig
from ...distributed.parallel_state import get_tp_group
from ...kernels.fused_rejection_sample import (
    tp_gumbel_onehot_rejection_from_local_logits,
)
from ...sampling_params import SamplingParams
from ..core.sched.output import SchedulerOutput
from ..sample.rejection_sampler import RejectionSampler, greedy_prefix
from ..sample.sampler import _fi_sampling, prepare_probs
from ..worker.gpu.input_batch import InputBatch
if TYPE_CHECKING:
    from ..worker.gpu.model_runner import GPUModelRunner
from .dspark_model import DSparkDraftModel

_GREEDY_PARAMS = SamplingParams()


@dataclass
class PendingDSparkStep:
    """In-flight async GPU DSpark step (Target + Verify + Observe + Propose)."""

    plan: SchedulerOutput
    ends: dict[str, int]
    req_ids: list[str]
    k_cur: int
    k_next: int
    is_stochastic: bool
    uniform_params: SamplingParams | None
    owners_gpu: torch.Tensor
    bonus_tok_gpu: torch.Tensor
    next_draft_gpu: torch.Tensor
    new_pos_gpu: torch.Tensor
    host_n_emit: torch.Tensor
    host_emitted: torch.Tensor
    host_next_draft: torch.Tensor
    ready: torch.cuda.Event
    step_stats: dict[str, Any]
    step_start: float
    width: int


def _onehot_rejection_gpu_uniform(
    probs_3d: torch.Tensor,
    cands_2d: torch.Tensor,
    k_lens_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact lossless vectorized GPU one-hot rejection sampling for uniform-K batch.

    Args:
        probs_3d: Target probabilities `[B, S, V]` where `S = K + 1`.
        cands_2d: One-hot greedy draft tokens `[B, K]` (int64).
        k_lens_t: Active draft count per request `[B]` (int64, `0 <= k <= K`).

    Returns:
        `(n_emit [B], emitted [B, S])` on GPU with ZERO CPU synchronization.
    """
    b, s, v = probs_3d.shape
    k = s - 1
    device = probs_3d.device
    row_idx = torch.arange(b, device=device, dtype=torch.long)

    if k == 0:
        p0 = probs_3d[:, 0, :]
        if _fi_sampling is not None:
            tok0 = _fi_sampling.sampling_from_probs(p0).to(torch.long)
        else:
            tok0 = torch.multinomial(p0, 1).squeeze(-1)
        return torch.ones(b, dtype=torch.long, device=device), tok0.unsqueeze(1)

    j_idx = torch.arange(k, device=device, dtype=torch.long)
    valid = j_idx.unsqueeze(0) < k_lens_t.unsqueeze(1)  # [B, K]
    # Target probability assigned to each drafted token: p_j(d_j)
    p_tok = probs_3d[:, :k, :].gather(2, cands_2d.unsqueeze(2)).squeeze(2)  # [B, K]
    u = torch.rand((b, k), device=device, dtype=torch.float32)
    accepted = (u < p_tok) & valid  # [B, K]
    cum_ok = accepted.to(torch.long).cumprod(dim=1)
    n_acc = cum_ok.sum(dim=1)  # [B] in [0, k_lens]
    n_emit = n_acc + 1  # [B] in [1, k_lens + 1]

    # Build final token distribution per request:
    # - If rejected at r = n_acc < k_lens: exact residual p_r(x) * 1[x != d_r] / (1 - p_r(d_r))
    # - If all accepted (n_acc == k_lens): bonus distribution p_{k_lens}(x)
    all_acc = n_acc >= k_lens_t
    p_final = probs_3d[row_idx, n_acc, :].clone()  # [B, V]
    rej_cands = cands_2d[row_idx, n_acc.clamp_max(k - 1)]  # [B]
    # Zero out rejected draft token only for requests that rejected
    orig_mass = p_final[row_idx, rej_cands]
    p_final[row_idx, rej_cands] = torch.where(
        all_acc, orig_mass, torch.zeros_like(orig_mass)
    )
    row_sum = p_final.sum(dim=-1, keepdim=True)
    # 100% branchless GPU fallback (ZERO CPU sync -> preserves full async DSpark overlap!)
    degenerate = row_sum <= 1e-12
    p_fallback = probs_3d[row_idx, n_acc, :]
    p_final = torch.where(degenerate, p_fallback, p_final)
    row_sum = torch.where(degenerate, torch.ones_like(row_sum), row_sum).clamp_min(1e-12)
    p_final = p_final / row_sum

    if _fi_sampling is not None:
        final_tok = _fi_sampling.sampling_from_probs(p_final).to(torch.long)
    else:
        final_tok = torch.multinomial(p_final, 1).squeeze(-1)

    emitted = torch.zeros((b, s), dtype=torch.long, device=device)
    emitted[:, :k].copy_(cands_2d)
    emitted[row_idx, n_acc] = final_tok
    return n_emit, emitted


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

        # Double-buffered pinned host staging for zero-sync GPU async DSpark steps
        max_b = max(1, draft_model.max_batch)
        max_s = draft_model.width + 1
        self._async_slot = 0
        self._host_n_emit = [
            torch.empty(max_b, dtype=torch.long, pin_memory=True) for _ in range(2)
        ]
        self._host_emitted = [
            torch.empty((max_b, max_s), dtype=torch.long, pin_memory=True)
            for _ in range(2)
        ]
        self._host_next_draft = [
            torch.empty((max_b, draft_model.width), dtype=torch.long, pin_memory=True)
            for _ in range(2)
        ]
        self.async_overlapped_steps = 0
        self._rng_step = 1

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
        """Finish any non-blocking host copy of proposals from the last sync step."""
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

    @torch.inference_mode()
    def launch_async_gpu_step(
        self,
        *,
        runner: GPUModelRunner,
        plan: SchedulerOutput,
        ends: dict[str, int],
        req_ids: list[str],
        owners_gpu: torch.Tensor,
        sampled_gpu: torch.Tensor,
        hidden_states: torch.Tensor,
        local_logits: torch.Tensor | None = None,
        k_cur: int,
        k_next: int,
        width: int,
        is_stochastic: bool,
        uniform_params: SamplingParams | None,
        step_stats: dict[str, Any],
        step_start: float,
    ) -> PendingDSparkStep:
        """Run GPU Verify + GPU Observe + GPU Propose + async D2H with ZERO CPU sync."""
        device = runner.device
        b = len(req_ids)
        stride = k_cur + 1
        active = b * stride
        slot = self._async_slot
        self._async_slot = 1 - slot

        if b == 0:
            # Idle DP replica: still participate in EP8 Draft propose collective!
            zero_in = torch.zeros(width, dtype=torch.long, device=device)
            if width > 0 and k_next > 0:
                _ = self.draft.propose(zero_in, zero_in, zero_in, num_candidates=k_next)
            ready = torch.cuda.Event()
            ready.record()
            empty_1d = torch.empty(0, dtype=torch.long, device=device)
            empty_2d = torch.empty((0, k_next), dtype=torch.long, device=device)
            return PendingDSparkStep(
                plan=plan,
                ends=ends,
                req_ids=req_ids,
                k_cur=k_cur,
                k_next=k_next,
                is_stochastic=is_stochastic,
                uniform_params=uniform_params,
                owners_gpu=empty_1d,
                bonus_tok_gpu=empty_1d,
                next_draft_gpu=empty_2d,
                new_pos_gpu=empty_1d,
                host_n_emit=self._host_n_emit[slot][:0],
                host_emitted=self._host_emitted[slot][:0, :stride],
                host_next_draft=self._host_next_draft[slot][:0, :k_next],
                ready=ready,
                step_stats=step_stats,
                step_start=step_start,
                width=width,
            )

        # 1) GPU Verify (Greedy OR Uniform Unseeded One-Hot Stochastic — ZERO CPU sync!)
        draft_mat = runner.buffers.input_ids[:active].view(b, stride)[:, 1:].to(torch.long)
        if not is_stochastic:
            target_mat = sampled_gpu[:active].view(b, stride)
            if k_cur > 0:
                matches = target_mat[:, :k_cur] == draft_mat
                n_acc = matches.to(torch.long).cumprod(dim=1).sum(dim=1)
            else:
                n_acc = torch.zeros(b, dtype=torch.long, device=device)
            n_emit = n_acc + 1
            emitted_gpu = target_mat
        else:
            assert uniform_params is not None
            tp = get_tp_group()
            if (
                local_logits is not None
                and uniform_params.top_k <= 0
            ):
                # Fused TP-distributed Online-LSE + Dual-Histogram Top-P/Min-P + Gumbel-Max rejection:
                # zero second lm_head GEMM, zero full-vocab all_gather, zero FlashInfer sort!
                lm = runner.model.lm_head
                self._rng_step += 1
                n_emit, emitted_gpu = tp_gumbel_onehot_rejection_from_local_logits(
                    local_logits[:active],
                    draft_mat,
                    temperature=uniform_params.temperature,
                    shard_start=lm.tp_rank * lm.shard_size,
                    vocab_size=lm.num_embeddings,
                    seed=self._rng_step,
                    tp_group=tp,
                    top_p=uniform_params.top_p,
                    min_p=uniform_params.min_p,
                )
                n_acc = n_emit - 1
            else:
                logits = (
                    runner.model.lm_head.gather_from_shard(local_logits[:active])
                    if local_logits is not None
                    else runner.model.compute_logits(hidden_states[:active])
                )
                buf = torch.empty((b, stride + 1), dtype=torch.long, device=device)
                if tp.is_first_rank:
                    probs_3d = prepare_probs(logits, uniform_params).view(b, stride, -1)
                    k_lens_t = torch.full((b,), k_cur, dtype=torch.long, device=device)
                    n_e, em = _onehot_rejection_gpu_uniform(probs_3d, draft_mat, k_lens_t)
                    buf[:, 0] = n_e
                    buf[:, 1:] = em
                if tp.world_size > 1:
                    tp.broadcast(buf, src=0)
                n_emit = buf[:, 0]
                emitted_gpu = buf[:, 1:]
                n_acc = n_emit - 1

        row_idx = torch.arange(b, device=device, dtype=torch.long)
        bonus_tok_gpu = emitted_gpu[row_idx, n_acc]

        # 2) GPU Observe (only committed positions j < n_emit[b] land in owner's draft KV)
        base_pos = runner.buffers.positions[:active].view(b, stride)[:, 0]
        new_pos_gpu = base_pos + n_emit
        j_offs = torch.arange(stride, device=device, dtype=torch.long)
        commit_mask = j_offs.unsqueeze(0) < n_emit.unsqueeze(1)  # [B, S]
        obs_idx = torch.arange(active, device=device, dtype=torch.long)
        obs_pos = (base_pos.unsqueeze(1) + j_offs.unsqueeze(0)).reshape(-1)
        window = self.draft.window
        real_slots = (owners_gpu.unsqueeze(1) * window + (obs_pos.view(b, stride) % window)).reshape(-1)
        # Distinct owner-0 pad slots (0..active-1 < window=128) prevent index_copy_ races
        pad_slots = obs_idx % window
        obs_slot = torch.where(commit_mask.reshape(-1), real_slots, pad_slots)
        self.draft.observe_gpu(obs_idx, obs_pos, obs_slot)

        # 3) GPU Propose (single unified CUDA Graph, padded to DP-synced width)
        if width > 0 and k_next > 0:
            if width > b:
                own_p = torch.zeros(width, dtype=torch.long, device=device)
                bon_p = torch.zeros(width, dtype=torch.long, device=device)
                pos_p = torch.zeros(width, dtype=torch.long, device=device)
                own_p[:b].copy_(owners_gpu)
                bon_p[:b].copy_(bonus_tok_gpu)
                pos_p[:b].copy_(new_pos_gpu)
            else:
                own_p, bon_p, pos_p = owners_gpu, bonus_tok_gpu, new_pos_gpu
            next_draft_gpu = self.draft.propose(
                own_p, bon_p, pos_p, num_candidates=k_next
            )[:b].clone()
        else:
            next_draft_gpu = torch.empty((b, 0), dtype=torch.long, device=device)

        # 4) Single non-blocking async D2H copy into alternating pinned slot
        h_n = self._host_n_emit[slot][:b]
        h_e = self._host_emitted[slot][:b, :stride]
        h_d = self._host_next_draft[slot][:b, :k_next]
        h_n.copy_(n_emit, non_blocking=True)
        h_e.copy_(emitted_gpu, non_blocking=True)
        if k_next > 0:
            h_d.copy_(next_draft_gpu, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()

        return PendingDSparkStep(
            plan=plan,
            ends=ends,
            req_ids=req_ids,
            k_cur=k_cur,
            k_next=k_next,
            is_stochastic=is_stochastic,
            uniform_params=uniform_params,
            owners_gpu=owners_gpu,
            bonus_tok_gpu=bonus_tok_gpu,
            next_draft_gpu=next_draft_gpu,
            new_pos_gpu=new_pos_gpu,
            host_n_emit=h_n,
            host_emitted=h_e,
            host_next_draft=h_d,
            ready=ready,
            step_stats=step_stats,
            step_start=step_start,
            width=width,
        )

    def drain_async_gpu_step(
        self,
        pending: PendingDSparkStep,
        *,
        scheduler,
        max_len: int,
        commit_fn,
        has_in_flight: bool = False,
    ) -> tuple[list[tuple[str, list[int], str | None]], dict[str, Any]]:
        """Synchronize one completed `PendingDSparkStep` and commit tokens to scheduler."""
        pending.ready.synchronize()
        b = len(pending.req_ids)
        outputs: dict[str, list[int]] = {}
        proposed = b * pending.k_cur
        accepted = 0
        if b > 0:
            n_list = pending.host_n_emit.tolist()
            e_list = pending.host_emitted.tolist()
            d_list = pending.host_next_draft.tolist() if pending.k_next > 0 else [[] for _ in range(b)]
            for idx_r, rid in enumerate(pending.req_ids):
                n_e = int(n_list[idx_r])
                outputs[rid] = [int(t) for t in e_list[idx_r][:n_e]]
                accepted += max(0, n_e - 1)
            events = commit_fn(
                pending.plan,
                pending.ends,
                None,
                verified=outputs,
                in_flight_window=pending.k_next + 1 if has_in_flight else 0,
            )
            # Populate spec_token_ids for any request that did not finish (only used if next step is NOT overlapped)
            if not has_in_flight:
                for idx_r, rid in enumerate(pending.req_ids):
                    req = scheduler.requests.get(rid)
                    if req is None:
                        continue
                    limit = max(
                        0,
                        min(
                            req.max_tokens - req.num_output_tokens - 1,
                            max_len - req.num_tokens - 1,
                        ),
                    )
                    req.spec_token_ids = [int(t) for t in d_list[idx_r][:limit]]
        else:
            events = []

        stats = dict(pending.step_stats)
        stats["draft_verified"] = proposed
        stats["draft_accepted"] = accepted
        stats["wall_ms"] = (time.perf_counter() - pending.step_start) * 1000.0
        return events, stats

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

        # Pre-batch all stochastic verifications using exact one-hot GPU rejection sampling!
        stoch_results: dict[str, list[int]] = {}
        stoch_items: list[tuple[str, int, int, list[int], SamplingParams, torch.Generator | None]] = []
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
                stoch_items.append(
                    (
                        key,
                        first,
                        examined_count,
                        candidates[:examined_count],
                        params,
                        generators.get(key),
                    )
                )

        if stoch_items:
            tp = get_tp_group()
            device = runner.device
            slices = [hidden_states[f : f + ec + 1] for _, f, ec, _, _, _ in stoch_items]
            lengths = [ec + 1 for _, _, ec, _, _, _ in stoch_items]
            cat_hidden = slices[0] if len(slices) == 1 else torch.cat(slices, dim=0)
            all_logits = runner.model.compute_logits(cat_hidden)
            max_out = max_k + 1
            buf = torch.zeros((len(stoch_items), max_out + 1), dtype=torch.long, device=device)
            if tp.is_first_rank:
                p0 = stoch_items[0][4]
                same_params = all(
                    (it[4].temperature, it[4].top_k, it[4].top_p, it[4].min_p)
                    == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                    for it in stoch_items
                )
                all_probs = prepare_probs(all_logits, p0) if same_params else None
                all_unseeded = all(it[5] is None for it in stoch_items)
                if all_unseeded:
                    if all_probs is None:
                        prob_chunks = []
                        ro = 0
                        for idx_s, item in enumerate(stoch_items):
                            ln = lengths[idx_s]
                            prob_chunks.append(prepare_probs(all_logits[ro : ro + ln], item[4]))
                            ro += ln
                        all_probs = torch.cat(prob_chunks, dim=0)

                    B = len(stoch_items)
                    max_c = max((len(it[3]) for it in stoch_items), default=0)
                    # Uniform-length fast path (zero scatter copy!)
                    if max_c > 0 and all(ln == max_c + 1 for ln in lengths):
                        cands_cpu = torch.tensor(
                            [it[3] for it in stoch_items], dtype=torch.long, pin_memory=True
                        )
                        cands_2d = cands_cpu.to(device, non_blocking=True)
                        k_lens_t = torch.full((B,), max_c, dtype=torch.long, device=device)
                        n_e, em = _onehot_rejection_gpu_uniform(
                            all_probs.view(B, max_c + 1, -1), cands_2d, k_lens_t
                        )
                        buf[:, 0] = n_e
                        buf[:, 1 : 1 + max_c + 1] = em
                    elif max_c == 0:
                        offs = torch.tensor(
                            [sum(lengths[:i]) + lengths[i] - 1 for i in range(B)],
                            dtype=torch.long,
                            pin_memory=True,
                        ).to(device, non_blocking=True)
                        p_fin = all_probs.index_select(0, offs)
                        if _fi_sampling is not None:
                            tok0 = _fi_sampling.sampling_from_probs(p_fin).to(torch.long)
                        else:
                            tok0 = torch.multinomial(p_fin, 1).squeeze(-1)
                        buf[:, 0] = 1
                        buf[:, 1] = tok0
                    else:
                        # Mixed k_lens (e.g. prefill completion k=0 + decode k=3 in same batch)
                        s_max = max_c + 1
                        v = all_probs.size(-1)
                        probs_3d = torch.zeros((B, s_max, v), dtype=all_probs.dtype, device=device)
                        cands_cpu = torch.zeros((B, max_c), dtype=torch.long, pin_memory=True)
                        k_lens_cpu = torch.zeros(B, dtype=torch.long, pin_memory=True)
                        ro = 0
                        for idx_s, (_, _, _, cands, _, _) in enumerate(stoch_items):
                            ln = lengths[idx_s]
                            probs_3d[idx_s, :ln].copy_(all_probs[ro : ro + ln])
                            kc = len(cands)
                            k_lens_cpu[idx_s] = kc
                            if kc > 0:
                                cands_cpu[idx_s, :kc] = torch.tensor(cands, dtype=torch.long)
                            ro += ln
                        n_e, em = _onehot_rejection_gpu_uniform(
                            probs_3d,
                            cands_cpu.to(device, non_blocking=True),
                            k_lens_cpu.to(device, non_blocking=True),
                        )
                        buf[:, 0] = n_e
                        buf[:, 1 : 1 + s_max] = em
                else:
                    # Seeded deterministic per-request exact one-hot rejection sampling
                    row_off = 0
                    for idx_s, (_key, _first, _ec, cands, params, gen) in enumerate(stoch_items):
                        ln = lengths[idx_s]
                        p_slice = (
                            all_probs[row_off : row_off + ln]
                            if all_probs is not None
                            else prepare_probs(all_logits[row_off : row_off + ln], params)
                        )
                        if not cands:
                            tok = torch.multinomial(p_slice[-1:], 1, generator=gen)
                            res = [int(tok.item())]
                        else:
                            k_c = len(cands)
                            u = torch.rand(k_c, device=device, dtype=torch.float32, generator=gen)
                            cand_t = torch.tensor(cands, device=device, dtype=torch.long)
                            p_tok = p_slice[:k_c].gather(1, cand_t.unsqueeze(1)).squeeze(1)
                            accept_mask = (u < p_tok).tolist()
                            res = []
                            rejected_at = -1
                            for ci, ok in enumerate(accept_mask):
                                if ok:
                                    res.append(int(cands[ci]))
                                else:
                                    rejected_at = ci
                                    break
                            if rejected_at >= 0:
                                residual = p_slice[rejected_at].clone()
                                residual[cands[rejected_at]] = 0.0
                                r_sum = residual.sum()
                                dist_vec = (
                                    residual / r_sum
                                    if float(r_sum.item()) > 1e-12
                                    else p_slice[rejected_at]
                                )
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

        if not observed:
            self.draft.observe(
                indices, [owners[i] for i in indices], [positions[i] for i in indices]
            )

        events = commit_fn(plan, ends, None, verified=outputs)

        eligible = [
            scheduler.requests[k] for k in outputs if k in scheduler.requests
        ]
        if dp_size > 1 and control_group is not None:
            sync = torch.tensor([len(eligible)], dtype=torch.int64)
            if dist.get_backend(control_group) == "nccl":
                sync = sync.to(runner.device)
            dist.all_reduce(sync, op=dist.ReduceOp.MAX, group=control_group)
            width = int(sync[0].item())
        else:
            width = len(eligible)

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

            # Unified single-graph proposal for BOTH Greedy and Stochastic requests!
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
            sampled, stats = runner.execute_step(batch, allow_graph=allow_graph)
            values = sampled.tolist()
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
