"""Reference verifiers and a compatibility adapter to the unified sampler."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from ...distributed.parallel_state import GroupCoordinator
from ...sampling_params import SamplingParams
from ..worker.gpu.input_batch import InputBatch, InputBuffers
from .output import SamplerOutput
from .sampler import _fi_sampling, prepare_probs, sample_from_logits, sample_packed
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
    """Legacy entry point. MRV2 uses Sampler for all batches."""

    def sample_batch(
        self,
        sample_hidden: torch.Tensor,
        input_batch: InputBatch,
        lm_head: ParallelLMHead,
        sampling_states: SamplingStates,
        prefill_len_gpu: torch.Tensor,
        input_buffers: InputBuffers,
    ) -> SamplerOutput:
        return sample_packed(
            sample_hidden, input_batch, lm_head, sampling_states, prefill_len_gpu, input_buffers,
        )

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
