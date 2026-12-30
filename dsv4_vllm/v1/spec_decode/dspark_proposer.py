"""DSparkProposer mirroring `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`.

Aligned with vLLM V1 MRV2 defaults:
- Unified single-graph drafting (`draft_sample_method = "greedy"`): one CUDA Graph
  serves both Greedy (`T=0`) and Stochastic (`T>0`) requests with zero `draft_probs`
  memory and zero graph-external TP full-vocab gathers.
- Exact lossless GPU one-hot rejection sampling (`accept prob = p(d)`, residual
  `p(x) * 1[x != d] / (1 - p(d))`) — 100% mathematically exact target distribution.
- Adaptive K (`K=4` for `active <= 2`, `K=3` for `3 <= active <= max_batch`).
"""

from __future__ import annotations

import torch

from ...config.speculative import SpeculativeConfig
from ..sample.sampler import _fi_sampling
from .dspark_model import DSparkDraftModel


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
    """MRV2 DSpark speculator attached to `GPUModelRunner`."""

    def __init__(
        self,
        draft_model: DSparkDraftModel,
        spec_config: SpeculativeConfig,
    ) -> None:
        self.draft = draft_model
        self.spec_config = spec_config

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

    @torch.inference_mode()
    def capture_graphs(
        self,
        *,
        pool=None,
        shared_expert_stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.draft.capture_graphs(pool=pool, shared_expert_stream=shared_expert_stream)

    @torch.inference_mode()
    def propose(
        self,
        slots_gpu: torch.Tensor,
        bonus_tok_gpu: torch.Tensor,
        new_pos_gpu: torch.Tensor,
        *,
        width: int,
        k_next: int,
    ) -> torch.Tensor:
        """Run unified single-graph DSpark draft propose padded to DP-synced `width`."""
        b = int(slots_gpu.size(0))
        device = slots_gpu.device
        if width <= 0 or k_next <= 0:
            return torch.empty((b, 0), dtype=torch.long, device=device)
        if width > b:
            own_p = torch.zeros(width, dtype=torch.long, device=device)
            bon_p = torch.zeros(width, dtype=torch.long, device=device)
            pos_p = torch.zeros(width, dtype=torch.long, device=device)
            own_p[:b].copy_(slots_gpu)
            bon_p[:b].copy_(bonus_tok_gpu)
            pos_p[:b].copy_(new_pos_gpu)
        else:
            own_p, bon_p, pos_p = slots_gpu, bonus_tok_gpu, new_pos_gpu
        return self.draft.propose(own_p, bon_p, pos_p, num_candidates=k_next)[:b].clone()

    @torch.inference_mode()
    def propose_dummy(
        self,
        *,
        width: int,
        k_next: int,
        device: torch.device,
    ) -> None:
        """Participate in EP8 draft propose collectives when this DP rank has 0 draft reqs."""
        if width > 0 and k_next > 0:
            zeros = torch.zeros(width, dtype=torch.long, device=device)
            _ = self.draft.propose(zeros, zeros, zeros, num_candidates=k_next)
