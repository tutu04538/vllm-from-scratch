"""Lossless speculative RejectionSampler mirroring `vllm/v1/worker/gpu/sample/rejection_sampler.py`."""

from __future__ import annotations

import torch
import torch.nn as nn

from ...distributed.parallel_state import GroupCoordinator
from ...sampling_params import SamplingParams
from .sampler import prepare_probs, sample_from_logits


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
    """Exact Leviathan et al. (2023) lossless speculative rejection sampling.

    - `target_logits`: `[K + 1, V]` target logits at positions `[0..K]`
    - `draft_tokens`: length-`K` draft token IDs
    - `draft_probs`: `[K, V]` normalized draft probabilities at positions `[0..K-1]`
    Returns `1 .. K+1` verified tokens whose exact marginal distribution matches target `p`.
    """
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


class RejectionSampler(nn.Module):
    """TP-synchronized speculative verifier supporting greedy and lossless stochastic modes."""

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
