"""Per-request stochastic sampling and lossless speculative rejection sampling."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

try:
    import flashinfer.sampling as _fi_sampling
except Exception:  # noqa: BLE001
    _fi_sampling = None


GREEDY_TEMP_EPS = 1e-5


@dataclass(frozen=True)
class SamplingSpec:
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    min_p: float = 0.0
    seed: int | None = None

    def __post_init__(self):
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k < -1:
            raise ValueError(f"top_k must be -1 or >= 0, got {self.top_k}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")

    @property
    def is_greedy(self) -> bool:
        return self.temperature < GREEDY_TEMP_EPS

    @classmethod
    def from_params(cls, params) -> "SamplingSpec":
        if isinstance(params, cls):
            return params
        return cls(
            temperature=float(getattr(params, "temperature", 0.0)),
            top_k=int(getattr(params, "top_k", -1)),
            top_p=float(getattr(params, "top_p", 1.0)),
            min_p=float(getattr(params, "min_p", 0.0)),
            seed=getattr(params, "seed", None),
        )


def _apply_min_p(probs: torch.Tensor, min_ps: list[float]) -> torch.Tensor:
    if not any(m > 0.0 for m in min_ps):
        return probs
    mp = torch.tensor(min_ps, device=probs.device, dtype=probs.dtype).unsqueeze(1)
    max_p, max_idx = probs.max(dim=-1, keepdim=True)
    keep = probs >= (max_p * mp)
    # Always preserve the argmax token so no row becomes all-zero.
    keep.scatter_(1, max_idx, True)
    probs = probs.masked_fill(~keep, 0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _apply_top_k_top_p_torch(
    probs: torch.Tensor, top_ks: list[int], top_ps: list[float]
) -> torch.Tensor:
    vocab = probs.shape[-1]
    out = probs.clone()
    for i, (k, p) in enumerate(zip(top_ks, top_ps)):
        row = out[i]
        if 0 < k < vocab:
            vals, idx = torch.topk(row, k)
            filtered = torch.zeros_like(row)
            filtered.scatter_(0, idx, vals)
            row = filtered
        if p < 1.0:
            sorted_p, sorted_idx = torch.sort(row, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            # Keep every token up to and including the first token that crosses top_p.
            remove = (cum - sorted_p) >= p
            remove[0] = False
            sorted_p = sorted_p.masked_fill(remove, 0.0)
            row = torch.zeros_like(row)
            row.scatter_(0, sorted_idx, sorted_p)
        total = row.sum()
        if total > 0:
            out[i] = row / total
        else:
            out[i].zero_()
            out[i, probs[i].argmax()] = 1.0
    return out


def prepare_probs(logits: torch.Tensor, specs: list[SamplingSpec]) -> torch.Tensor:
    """Convert raw float32 logits [B, V] into normalized filtered probabilities [B, V]."""
    if len(specs) != logits.shape[0]:
        raise ValueError("specs length must match logits batch dimension")
    vocab = logits.shape[-1]
    device = logits.device
    temps = torch.tensor(
        [1.0 if s.is_greedy else s.temperature for s in specs],
        device=device,
        dtype=torch.float32,
    ).unsqueeze(1)
    scaled = logits.float() / temps
    probs = torch.softmax(scaled, dim=-1)

    min_ps = [0.0 if s.is_greedy else s.min_p for s in specs]
    probs = _apply_min_p(probs, min_ps)

    top_ks = [vocab if (s.is_greedy or s.top_k <= 0 or s.top_k >= vocab) else s.top_k for s in specs]
    top_ps = [1.0 if s.is_greedy else s.top_p for s in specs]
    need_k = any(k < vocab for k in top_ks)
    need_p = any(p < 1.0 for p in top_ps)

    if need_k or need_p:
        if _fi_sampling is not None and probs.is_cuda:
            if need_k:
                k_t = torch.tensor(top_ks, device=device, dtype=torch.int32)
                probs = _fi_sampling.top_k_renorm_probs(probs.contiguous(), k_t)
            if need_p:
                p_t = torch.tensor(top_ps, device=device, dtype=torch.float32)
                probs = _fi_sampling.top_p_renorm_probs(probs.contiguous(), p_t)
        else:
            probs = _apply_top_k_top_p_torch(probs, top_ks, top_ps)

    # Greedy rows become exact one-hot distributions.
    for i, s in enumerate(specs):
        if s.is_greedy:
            best = logits[i].argmax()
            probs[i].zero_()
            probs[i, best] = 1.0
    return probs


def sample_from_logits(
    logits: torch.Tensor,
    specs: list[SamplingSpec],
    generators: list[torch.Generator | None] | None = None,
    parallel=None,
) -> torch.Tensor:
    """Sample token IDs [B] (int64) from logits [B, V], synchronized across TP4."""
    bsz, vocab = logits.shape
    device = logits.device
    if generators is None:
        generators = [None] * bsz

    if parallel is not None and parallel.tp > 1 and parallel.shard != 0:
        tokens = torch.empty(bsz, device=device, dtype=torch.long)
        dist.broadcast(tokens, src=parallel.replica * parallel.tp, group=parallel.group)
        return tokens

    tokens = torch.empty(bsz, device=device, dtype=torch.long)
    greedy_idx = [i for i, s in enumerate(specs) if s.is_greedy]
    stoch_idx = [i for i, s in enumerate(specs) if not s.is_greedy]

    if greedy_idx:
        g_t = torch.tensor(greedy_idx, device=device, dtype=torch.long)
        tokens.index_copy_(0, g_t, logits.index_select(0, g_t).argmax(dim=-1))

    if stoch_idx:
        s_t = torch.tensor(stoch_idx, device=device, dtype=torch.long)
        s_logits = logits.index_select(0, s_t).float()
        s_specs = [specs[i] for i in stoch_idx]
        s_gens = [generators[i] for i in stoch_idx]
        no_custom_gen = all(g is None for g in s_gens)
        no_min_p = all(s.min_p == 0.0 for s in s_specs)

        if _fi_sampling is not None and logits.is_cuda and no_custom_gen and no_min_p:
            temps = torch.tensor(
                [s.temperature for s in s_specs], device=device, dtype=torch.float32
            ).unsqueeze(1)
            probs = torch.softmax(s_logits / temps, dim=-1).contiguous()
            k_t = torch.tensor(
                [vocab if (s.top_k <= 0 or s.top_k >= vocab) else s.top_k for s in s_specs],
                device=device,
                dtype=torch.int32,
            )
            p_t = torch.tensor(
                [s.top_p for s in s_specs], device=device, dtype=torch.float32
            )
            sampled = _fi_sampling.top_k_top_p_sampling_from_probs(
                probs, top_k=k_t, top_p=p_t
            ).long()
            tokens.index_copy_(0, s_t, sampled)
        else:
            probs = prepare_probs(s_logits, s_specs)
            if no_custom_gen:
                sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                tokens.index_copy_(0, s_t, sampled)
            else:
                for local_i, (orig_i, gen) in enumerate(zip(stoch_idx, s_gens)):
                    tokens[orig_i] = torch.multinomial(
                        probs[local_i], num_samples=1, generator=gen
                    )[0]

    if parallel is not None and parallel.tp > 1:
        dist.broadcast(tokens, src=parallel.replica * parallel.tp, group=parallel.group)
    return tokens


def rejection_sample_prefix(
    target_logits: torch.Tensor,
    candidates: list[int],
    draft_probs: torch.Tensor,
    spec: SamplingSpec,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Lossless speculative rejection sampling (Leviathan et al. 2023).

    Args:
        target_logits: [K + 1, V] raw float32 logits from the target model.
        candidates: K draft token IDs proposed by the draft model.
        draft_probs: [K, V] normalized filtered draft probabilities q_0..q_{K-1}.
        spec: request SamplingSpec (must be non-greedy).
        generator: optional torch.Generator for reproducibility.

    Returns:
        Accepted prefix plus one corrected or bonus token (length 1..K+1).
    """
    k = len(candidates)
    target_probs = prepare_probs(target_logits, [spec] * (k + 1))
    if k == 0:
        tok = torch.multinomial(target_probs[0], num_samples=1, generator=generator)[0]
        return [int(tok)]

    device = target_logits.device
    u = torch.rand(k, device=device, dtype=torch.float32, generator=generator)
    cand_t = torch.tensor(candidates, device=device, dtype=torch.long)
    row_idx = torch.arange(k, device=device, dtype=torch.long)
    p_cand = target_probs[row_idx, cand_t]
    q_cand = draft_probs[row_idx, cand_t]

    # Accept candidate j iff u_j * q_j(x_j) <= p_j(x_j).
    accepted_mask = (u * q_cand <= p_cand).tolist()
    for j, ok in enumerate(accepted_mask):
        if not ok:
            residual = torch.clamp(target_probs[j] - draft_probs[j], min=0.0)
            res_sum = residual.sum()
            if res_sum > 1e-12:
                dist_j = residual / res_sum
            else:
                dist_j = target_probs[j]
            corr = torch.multinomial(dist_j, num_samples=1, generator=generator)[0]
            return list(candidates[:j]) + [int(corr)]

    bonus = torch.multinomial(target_probs[k], num_samples=1, generator=generator)[0]
    return list(candidates) + [int(bonus)]
