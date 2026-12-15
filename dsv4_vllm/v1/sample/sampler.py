"""FlashInfer SM120 + seeded PyTorch Sampler mirroring `vllm/v1/worker/gpu/sample/sampler.py`."""

from __future__ import annotations

import torch
import torch.nn as nn

from ...distributed.parallel_state import GroupCoordinator
from ...sampling_params import SamplingParams

try:
    import flashinfer.sampling as _fi_sampling
except Exception:
    _fi_sampling = None


def _apply_min_p(probs: torch.Tensor, min_p: float) -> torch.Tensor:
    if min_p <= 0.0:
        return probs
    threshold = probs.amax(dim=-1, keepdim=True) * float(min_p)
    filtered = torch.where(probs >= threshold, probs, torch.zeros_like(probs))
    denom = filtered.sum(dim=-1, keepdim=True)
    return torch.where(denom > 0, filtered / denom.clamp_min(1e-12), probs)


def _apply_top_k_top_p_torch(
    probs: torch.Tensor, top_k: int, top_p: float
) -> torch.Tensor:
    vocab = probs.size(-1)
    if 0 < top_k < vocab:
        kth = torch.topk(probs, top_k, dim=-1).values[..., -1:]
        probs = torch.where(probs >= kth, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        remove = (cdf - sorted_probs) > top_p
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
    return probs


def prepare_probs(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Compute exact normalized target/draft sampling distribution after T/top_k/top_p/min_p."""
    logits_f32 = logits.float()
    if params.is_greedy:
        out = torch.zeros_like(logits_f32)
        idx = logits_f32.argmax(dim=-1, keepdim=True)
        out.scatter_(-1, idx, 1.0)
        return out

    scaled = logits_f32 / float(params.temperature)
    probs = torch.softmax(scaled, dim=-1)
    vocab = probs.size(-1)
    use_fi = _fi_sampling is not None and probs.is_cuda

    if 0 < params.top_k < vocab:
        if use_fi:
            probs = _fi_sampling.top_k_renorm_probs(probs, params.top_k)
        else:
            probs = _apply_top_k_top_p_torch(probs, params.top_k, 1.0)
    if params.top_p < 1.0:
        if use_fi:
            probs = _fi_sampling.top_p_renorm_probs(probs, params.top_p)
        else:
            probs = _apply_top_k_top_p_torch(probs, -1, params.top_p)
    if params.min_p > 0.0:
        probs = _apply_min_p(probs, params.min_p)
    return probs


def _sample_row_torch(
    probs_row: torch.Tensor, generator: torch.Generator | None
) -> torch.Tensor:
    return torch.multinomial(probs_row, num_samples=1, generator=generator).squeeze(-1)


def sample_from_logits(
    logits: torch.Tensor,
    params_list: list[SamplingParams],
    generators: list[torch.Generator | None] | None = None,
    *,
    tp_group: GroupCoordinator | None = None,
) -> torch.Tensor:
    """Sample `[B]` token IDs for a mixed greedy/stochastic batch, synchronized across TP."""
    batch = logits.size(0)
    device = logits.device
    if generators is None:
        generators = [None] * batch

    sampled = torch.empty(batch, dtype=torch.long, device=device)
    is_leader = tp_group is None or tp_group.is_first_rank

    if is_leader:
        greedy_idx: list[int] = []
        fast_fi_idx: list[int] = []
        general_idx: list[int] = []
        for i, (p, g) in enumerate(zip(params_list, generators)):
            if p.is_greedy:
                greedy_idx.append(i)
            elif (
                _fi_sampling is not None
                and logits.is_cuda
                and g is None
                and p.min_p == 0.0
            ):
                fast_fi_idx.append(i)
            else:
                general_idx.append(i)

        if greedy_idx:
            idx = torch.tensor(greedy_idx, dtype=torch.long, device=device)
            sampled.index_copy_(0, idx, logits.index_select(0, idx).argmax(dim=-1))

        if fast_fi_idx:
            vocab = logits.size(-1)
            all_fast = len(fast_fi_idx) == batch
            p0 = params_list[fast_fi_idx[0]]
            same_hp = all(
                params_list[i].temperature == p0.temperature
                and params_list[i].top_k == p0.top_k
                and params_list[i].top_p == p0.top_p
                for i in fast_fi_idx
            )
            if all_fast and same_hp:
                # 100% zero H2D copy path: keeps AsyncScheduler CPU-GPU pipeline completely non-blocking!
                probs = torch.softmax(logits.float() / float(p0.temperature), dim=-1)
                k0 = p0.top_k if p0.top_k > 0 else vocab
                tok = _fi_sampling.top_k_top_p_sampling_from_probs(
                    probs, top_k=k0, top_p=float(p0.top_p), deterministic=False
                ).to(torch.long)
                sampled.copy_(tok)
            else:
                idx = torch.tensor(fast_fi_idx, dtype=torch.long, pin_memory=True).to(
                    device, non_blocking=True
                )
                sub_logits = logits.index_select(0, idx).float()
                if same_hp:
                    probs = torch.softmax(sub_logits / float(p0.temperature), dim=-1)
                    k0 = p0.top_k if p0.top_k > 0 else vocab
                    tok = _fi_sampling.top_k_top_p_sampling_from_probs(
                        probs, top_k=k0, top_p=float(p0.top_p), deterministic=False
                    ).to(torch.long)
                else:
                    temps = torch.tensor(
                        [params_list[i].temperature for i in fast_fi_idx],
                        dtype=torch.float32,
                        pin_memory=True,
                    ).to(device, non_blocking=True).unsqueeze(-1)
                    probs = torch.softmax(sub_logits / temps, dim=-1)
                    top_k = torch.tensor(
                        [params_list[i].top_k if params_list[i].top_k > 0 else vocab for i in fast_fi_idx],
                        dtype=torch.int32,
                        pin_memory=True,
                    ).to(device, non_blocking=True)
                    top_p = torch.tensor(
                        [params_list[i].top_p for i in fast_fi_idx],
                        dtype=torch.float32,
                        pin_memory=True,
                    ).to(device, non_blocking=True)
                    tok = _fi_sampling.top_k_top_p_sampling_from_probs(
                        probs, top_k=top_k, top_p=top_p, deterministic=False
                    ).to(torch.long)
                sampled.index_copy_(0, idx, tok)

        for i in general_idx:
            p = params_list[i]
            probs_row = prepare_probs(logits[i : i + 1], p)
            sampled[i] = _sample_row_torch(probs_row, generators[i])[0]

    if tp_group is not None and tp_group.world_size > 1:
        tp_group.broadcast(sampled, src=0)
    return sampled


class Sampler(nn.Module):
    """Stateful MRV2 Sampler module wrapping `sample_from_logits`."""

    def forward(
        self,
        logits: torch.Tensor,
        params_list: list[SamplingParams],
        generators: list[torch.Generator | None] | None = None,
        *,
        tp_group: GroupCoordinator | None = None,
    ) -> torch.Tensor:
        return sample_from_logits(logits, params_list, generators, tp_group=tp_group)
