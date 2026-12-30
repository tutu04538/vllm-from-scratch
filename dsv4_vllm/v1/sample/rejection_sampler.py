"""Lossless speculative RejectionSampler mirroring `vllm/v1/worker/gpu/sample/rejection_sampler.py`.

Encapsulates both:
- Pure-decode uniform-K fast path:
  - Greedy: zero-sync `cumprod` verification (reuses Decode CUDA Graph `precomputed_greedy`)
  - Stochastic (`top_k <= 0`): single-pass TP-sharded Online-LSE Gumbel-Max + fused One-Hot
    rejection Triton kernel directly on `local_logits` (zero full-vocab AllGather, zero 2nd lm_head)
  - Stochastic (`top_k > 0`): vectorized branchless GPU one-hot rejection + TP broadcast
- General mixed path (Final Prefill, Mixed Prefill+Decode, Heterogeneous K, or Seeded)
- GPU-side `get_num_sampled_and_rejected` masking for non-final prefill chunks
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from ...distributed.parallel_state import GroupCoordinator, get_tp_group
from ...kernels.fused_rejection_sample import tp_gumbel_onehot_rejection_from_local_logits
from ...sampling_params import SamplingParams
from ..worker.gpu.input_batch import InputBatch, InputBuffers, get_num_sampled_and_rejected
from .output import SamplerOutput
from .sampler import _fi_sampling, prepare_probs, sample_from_logits
from .states import SamplingStates

if TYPE_CHECKING:
    from ...model_executor.layers.vocab_parallel_embedding import ParallelLMHead


def greedy_prefix(target_tokens: list[int], draft_tokens: list[int]) -> list[int]:
    for i, tok in enumerate(draft_tokens):
        if tok != target_tokens[i]:
            return target_tokens[: i + 1]
    return target_tokens[: len(draft_tokens) + 1]


def rejection_sample_prefix(
    target_logits: torch.Tensor,
    draft_tokens: list[int],
    draft_probs: torch.Tensor,
    params: SamplingParams,
    *,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Exact Leviathan et al. (2023) lossless speculative rejection sampling."""
    k = len(draft_tokens)
    device = target_logits.device
    p_all = prepare_probs(target_logits, params)
    if k == 0:
        tok = torch.multinomial(p_all[0:1], 1, generator=generator)
        return [int(tok.item())]

    u = torch.rand(k, device=device, dtype=torch.float32, generator=generator)
    accepted: list[int] = []
    for i in range(k):
        tok_id = int(draft_tokens[i])
        p_i = p_all[i]
        q_i = draft_probs[i].float()
        p_tok = p_i[tok_id]
        q_tok = q_i[tok_id]
        accept_prob = (p_tok / q_tok.clamp_min(1e-12)).clamp_max(1.0)
        if float(u[i].item()) < float(accept_prob.item()):
            accepted.append(tok_id)
        else:
            residual = (p_i - q_i).clamp_min(0.0)
            r_sum = residual.sum()
            dist_vec = (residual / r_sum) if float(r_sum.item()) > 1e-12 else p_i
            corr = torch.multinomial(dist_vec.unsqueeze(0), 1, generator=generator)
            accepted.append(int(corr.item()))
            return accepted

    bonus = torch.multinomial(p_all[k : k + 1], 1, generator=generator)
    accepted.append(int(bonus.item()))
    return accepted


def _onehot_rejection_gpu_uniform(
    probs_3d: torch.Tensor,
    cands_2d: torch.Tensor,
    k_lens_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact lossless vectorized GPU one-hot rejection sampling for uniform-K batch."""
    b, s, _v = probs_3d.shape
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
    valid = j_idx.unsqueeze(0) < k_lens_t.unsqueeze(1)
    p_tok = probs_3d[:, :k, :].gather(2, cands_2d.unsqueeze(2)).squeeze(2)
    u = torch.rand((b, k), device=device, dtype=torch.float32)
    accepted = (u < p_tok) & valid
    cum_ok = accepted.to(torch.long).cumprod(dim=1)
    n_acc = cum_ok.sum(dim=1)
    n_emit = n_acc + 1

    all_acc = n_acc >= k_lens_t
    p_final = probs_3d[row_idx, n_acc, :].clone()
    rej_cands = cands_2d[row_idx, n_acc.clamp_max(k - 1)]
    orig_mass = p_final[row_idx, rej_cands]
    p_final[row_idx, rej_cands] = torch.where(
        all_acc, orig_mass, torch.zeros_like(orig_mass)
    )
    row_sum = p_final.sum(dim=-1, keepdim=True)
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


class RejectionSampler(nn.Module):
    """TP-synchronized speculative verifier mirroring upstream `RejectionSampler`."""

    def __init__(self) -> None:
        super().__init__()
        self._rng_step = 1

    def sample_batch(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        lm_head: ParallelLMHead,
        sampling_states: SamplingStates,
        prefill_len_gpu: torch.Tensor,
        input_buffers: InputBuffers,
        *,
        local_logits: torch.Tensor | None = None,
        precomputed_greedy: torch.Tensor | None = None,
        decode_mode: bool = False,
    ) -> SamplerOutput:
        """Verify drafted tokens + sample bonus/prefill tokens for the entire `InputBatch`."""
        device = hidden_states.device
        b = input_batch.num_reqs
        if b == 0:
            empty_toks = torch.empty((0, 1), dtype=torch.long, device=device)
            empty_1d = torch.empty(0, dtype=torch.long, device=device)
            return SamplerOutput(empty_toks, empty_1d, empty_1d)

        idx_np = input_batch.idx_mapping_np
        q_starts = input_batch.query_start_loc_np
        cu_logits = input_batch.cu_num_logits_np
        k_per_req = (
            input_batch.num_draft_tokens_per_req
            if input_batch.num_draft_tokens_per_req is not None
            else [0] * b
        )
        is_prefill_np = input_batch.is_prefilling_np
        is_non_final = is_prefill_np & (
            (input_batch.num_computed_prefill_tokens_np + input_batch.num_scheduled_tokens)
            < input_batch.prefill_len_np
        )

        # ---- Fast Path: Pure-Decode Uniform-K GPU Verify (ZERO CPU sync!) ----
        k0 = int(k_per_req[0])
        uniform_k = (not input_batch.has_prefill) and all(int(k_per_req[i]) == k0 for i in range(b))
        params_list = [sampling_states.params_by_idx[int(idx_np[i])] for i in range(b)]
        all_greedy = all(p is not None and p.is_greedy for p in params_list)
        uniform_params: SamplingParams | None = None
        fast_uniform = uniform_k

        if fast_uniform and not all_greedy:
            all_unseeded = all(
                p is not None
                and (not p.is_greedy)
                and sampling_states.generators_by_idx[int(idx_np[i])] is None
                for i, p in enumerate(params_list)
            )
            if all_unseeded:
                p0 = params_list[0]
                assert p0 is not None
                if all(
                    p is not None
                    and (p.temperature, p.top_k, p.top_p, p.min_p)
                    == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                    for p in params_list
                ):
                    uniform_params = p0
                else:
                    fast_uniform = False
            else:
                fast_uniform = False

        if fast_uniform:
            stride = k0 + 1
            active = b * stride
            draft_mat = input_batch.input_ids[:active].view(b, stride)[:, 1:].to(torch.long)

            if all_greedy:
                if decode_mode and precomputed_greedy is not None:
                    target_mat = precomputed_greedy[:active].view(b, stride)
                else:
                    target_mat = lm_head.greedy(hidden_states[:active]).view(b, stride)
                if k0 > 0:
                    matches = target_mat[:, :k0] == draft_mat
                    n_acc = matches.to(torch.long).cumprod(dim=1).sum(dim=1)
                else:
                    n_acc = input_buffers.zeros_reqs[:b]
                n_emit_raw = n_acc + 1
                emitted_gpu = target_mat
            else:
                assert uniform_params is not None
                tp = get_tp_group()
                local_l = local_logits
                if local_l is None and uniform_params.top_k <= 0:
                    local_l = torch.mm(hidden_states[:active], lm_head.weight.T)
                if local_l is not None and uniform_params.top_k <= 0:
                    self._rng_step += 1
                    n_emit_raw, emitted_gpu = tp_gumbel_onehot_rejection_from_local_logits(
                        local_l,
                        draft_mat,
                        temperature=uniform_params.temperature,
                        shard_start=lm_head.tp_rank * lm_head.shard_size,
                        vocab_size=lm_head.num_embeddings,
                        seed=self._rng_step,
                        tp_group=tp,
                        top_p=uniform_params.top_p,
                        min_p=uniform_params.min_p,
                    )
                else:
                    logits = (
                        lm_head.gather_from_shard(local_l)
                        if local_l is not None
                        else lm_head.compute_logits(hidden_states[:active])
                    )
                    buf = torch.empty((b, stride + 1), dtype=torch.long, device=device)
                    if tp.is_first_rank:
                        probs_3d = prepare_probs(logits, uniform_params).view(b, stride, -1)
                        k_lens_t = torch.full((b,), k0, dtype=torch.long, device=device)
                        n_e, em = _onehot_rejection_gpu_uniform(probs_3d, draft_mat, k_lens_t)
                        buf[:, 0] = n_e
                        buf[:, 1:] = em
                    if tp.world_size > 1:
                        tp.broadcast(buf, src=0)
                    n_emit_raw = buf[:, 0]
                    emitted_gpu = buf[:, 1:]

            num_sampled, num_rejected = get_num_sampled_and_rejected(
                n_emit_raw,
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                prefill_len_gpu,
                    )
            return SamplerOutput(emitted_gpu, num_sampled, num_rejected)

        # ---- General Path: Prefill, Mixed Prefill+Decode, Heterogeneous K, or Seeded ----
        max_stride = max((int(cu_logits[i + 1] - cu_logits[i]) for i in range(b)), default=1)
        emitted_gpu = torch.zeros((b, max_stride), dtype=torch.long, device=device)
        n_emit_raw = torch.ones(b, dtype=torch.long, device=device)
        tp = get_tp_group()

        # 1) Batched stochastic logits & lossless rejection across all active stochastic reqs.
        stoch_items: list[tuple[int, bool, int, int, SamplingParams, torch.Generator | None, int, int]] = []
        stoch_row_indices: list[int] = []
        for i in range(b):
            if is_non_final[i]:
                continue
            ridx = int(idx_np[i])
            p = sampling_states.params_by_idx[ridx]
            assert p is not None
            if not p.is_greedy:
                gen = sampling_states.generators_by_idx[ridx]
                is_pf = bool(is_prefill_np[i])
                q_s, q_e = int(q_starts[i]), int(q_starts[i + 1])
                k_c = 0 if is_pf else int(k_per_req[i])
                r0 = (q_e - 1) if is_pf else q_s
                ln = 1 if is_pf else (k_c + 1)
                stoch_items.append((i, is_pf, q_s, k_c, p, gen, len(stoch_row_indices), ln))
                stoch_row_indices.extend(range(r0, r0 + ln))

        if stoch_items:
            sr_gpu = input_buffers.copy_row_indices_uva(stoch_row_indices)
            all_logits = lm_head.compute_logits(hidden_states.index_select(0, sr_gpu))
            buf = torch.zeros((len(stoch_items), max_stride + 1), dtype=torch.long, device=device)
            if tp.is_first_rank:
                p0 = stoch_items[0][4]
                same_p = all(
                    (it[4].temperature, it[4].top_k, it[4].top_p, it[4].min_p)
                    == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                    for it in stoch_items
                )
                all_probs = prepare_probs(all_logits, p0) if same_p else None
                for idx_s, (_i, is_pf, q_s, k_c, params, gen, off_s, ln_s) in enumerate(stoch_items):
                    p_slice = (
                        all_probs[off_s : off_s + ln_s]
                        if all_probs is not None
                        else prepare_probs(all_logits[off_s : off_s + ln_s], params)
                    )
                    if is_pf or k_c == 0:
                        tok = torch.multinomial(p_slice[-1:], 1, generator=gen).squeeze()
                        buf[idx_s, 0] = 1
                        buf[idx_s, 1] = tok
                    else:
                        draft_i = input_batch.input_ids[q_s + 1 : q_s + 1 + k_c].to(torch.long)
                        if gen is None:
                            n_e_1, em_1 = _onehot_rejection_gpu_uniform(
                                p_slice.unsqueeze(0),
                                draft_i.unsqueeze(0),
                                torch.tensor([k_c], dtype=torch.long, device=device),
                            )
                            buf[idx_s, 0] = n_e_1[0]
                            buf[idx_s, 1 : 1 + ln_s] = em_1[0]
                        else:
                            u = torch.rand(k_c, device=device, dtype=torch.float32, generator=gen)
                            p_tok = p_slice[:k_c].gather(1, draft_i.unsqueeze(1)).squeeze(1)
                            acc_mask = (u < p_tok).tolist()
                            res: list[int] = []
                            rej = -1
                            for ci, ok in enumerate(acc_mask):
                                if ok:
                                    res.append(int(draft_i[ci].item()))
                                else:
                                    rej = ci
                                    break
                            if rej >= 0:
                                residual = p_slice[rej].clone()
                                residual[draft_i[rej]] = 0.0
                                r_sum = residual.sum()
                                dist_v = (
                                    residual / r_sum
                                    if float(r_sum.item()) > 1e-12
                                    else p_slice[rej]
                                )
                                res.append(
                                    int(torch.multinomial(dist_v.unsqueeze(0), 1, generator=gen).item())
                                )
                            else:
                                res.append(
                                    int(
                                        torch.multinomial(
                                            p_slice[k_c : k_c + 1], 1, generator=gen
                                        ).item()
                                    )
                                )
                            buf[idx_s, 0] = len(res)
                            buf[idx_s, 1 : 1 + len(res)] = torch.tensor(
                                res, dtype=torch.long, device=device
                            )
            if tp.world_size > 1:
                tp.broadcast(buf, src=0)
            for idx_s, (i, *_rest) in enumerate(stoch_items):
                n_emit_raw[i] = buf[idx_s, 0]
                emitted_gpu[i] = buf[idx_s, 1:]

        # 2) Compute greedy tokens ONCE for active greedy rows when not already computed in-graph.
        greedy_src = precomputed_greedy
        if (not decode_mode) or (greedy_src is None):
            greedy_row_indices: list[int] = []
            for i in range(b):
                if is_non_final[i]:
                    continue
                p = sampling_states.params_by_idx[int(idx_np[i])]
                assert p is not None
                if p.is_greedy:
                    q_s, q_e = int(q_starts[i]), int(q_starts[i + 1])
                    if bool(is_prefill_np[i]):
                        greedy_row_indices.append(q_e - 1)
                    else:
                        greedy_row_indices.extend(range(q_s, q_s + int(k_per_req[i]) + 1))
            if greedy_row_indices:
                assert precomputed_greedy is not None
                g_idx = input_buffers.copy_row_indices_uva(greedy_row_indices)
                precomputed_greedy.index_copy_(
                    0, g_idx, lm_head.greedy(hidden_states.index_select(0, g_idx))
                )
                greedy_src = precomputed_greedy

        for i in range(b):
            if is_non_final[i]:
                continue
            p = sampling_states.params_by_idx[int(idx_np[i])]
            assert p is not None
            if not p.is_greedy:
                continue
            assert greedy_src is not None
            q_s, q_e = int(q_starts[i]), int(q_starts[i + 1])
            if bool(is_prefill_np[i]):
                emitted_gpu[i, 0] = greedy_src[q_e - 1]
                n_emit_raw[i] = 1
            else:
                k_c = int(k_per_req[i])
                stride_i = k_c + 1
                t_vec = greedy_src[q_s : q_s + stride_i]
                if k_c > 0:
                    draft_i = input_batch.input_ids[q_s + 1 : q_s + stride_i].to(torch.long)
                    m = (t_vec[:k_c] == draft_i).to(torch.long).cumprod(dim=0).sum()
                else:
                    m = torch.zeros((), dtype=torch.long, device=device)
                emitted_gpu[i, :stride_i] = t_vec
                n_emit_raw[i] = m + 1

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            n_emit_raw,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            prefill_len_gpu,
        )
        return SamplerOutput(emitted_gpu, num_sampled, num_rejected)

    def verify_stochastic_request(
        self,
        lm_head_logits_fn,
        hidden_slice: torch.Tensor,
        candidates: list[int],
        draft_probs: torch.Tensor | None,
        params: SamplingParams,
        generator: torch.Generator | None,
        max_out: int,
        *,
        tp_group: GroupCoordinator,
    ) -> list[int]:
        device = hidden_slice.device
        target_logits = lm_head_logits_fn(hidden_slice)
        buf = torch.zeros(max_out + 1, dtype=torch.long, device=device)
        if tp_group.is_first_rank:
            if not candidates or draft_probs is None:
                tok = sample_from_logits(
                    target_logits[-1:], [params], [generator], tp_group=None
                )
                result = [int(tok[0].item())]
            else:
                k = len(candidates)
                result = rejection_sample_prefix(
                    target_logits,
                    list(candidates),
                    draft_probs[:k],
                    params,
                    generator=generator,
                )
            buf[0] = len(result)
            buf[1 : 1 + len(result)] = torch.tensor(
                result, dtype=torch.long, device=device
            )
        if tp_group.world_size > 1:
            tp_group.broadcast(buf, src=0)
        n_out = int(buf[0].item())
        return buf[1 : 1 + n_out].tolist()
