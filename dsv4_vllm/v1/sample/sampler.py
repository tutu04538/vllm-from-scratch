"""MRV2 Sampler mirroring `vllm/v1/worker/gpu/sample/sampler.py`.

Owns `SamplingStates` and encapsulates all non-speculative sampling paths:
- Zero-GEMM Decode CUDA Graph greedy reuse
- Single-pass TP-sharded Online-LSE Gumbel-Max + 2-Pass Distributed Histogram Top-P Triton fast path
- FlashInfer SM120 / seeded PyTorch fallback for mixed greedy/stochastic/top-k/seeded batches
- GPU-side `get_num_sampled_and_rejected` masking for non-final prefill chunks
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from ...distributed.parallel_state import GroupCoordinator, get_tp_group
from ...kernels.fused_rejection_sample import tp_gumbel_sample_from_local_logits
from ...sampling_params import SamplingParams
from ..worker.gpu.input_batch import InputBatch, InputBuffers, get_num_sampled_and_rejected
from .output import SamplerOutput
from .states import SamplingStates

if TYPE_CHECKING:
    from ...model_executor.layers.vocab_parallel_embedding import ParallelLMHead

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
            assert _fi_sampling is not None
            idx = torch.tensor(fast_fi_idx, dtype=torch.long, device=device)
            sub_logits = logits.index_select(0, idx).float()
            temps = torch.tensor(
                [params_list[i].temperature for i in fast_fi_idx],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(-1)
            probs = torch.softmax(sub_logits / temps, dim=-1)
            vocab = probs.size(-1)
            top_ks = [
                params_list[i].top_k if 0 < params_list[i].top_k < vocab else vocab
                for i in fast_fi_idx
            ]
            top_ps = [float(params_list[i].top_p) for i in fast_fi_idx]
            has_k = any(k < vocab for k in top_ks)
            has_p = any(p < 1.0 for p in top_ps)
            if has_k and has_p:
                k_t = torch.tensor(top_ks, dtype=torch.int32, device=device)
                p_t = torch.tensor(top_ps, dtype=torch.float32, device=device)
                toks = _fi_sampling.top_k_top_p_sampling_from_probs(probs, k_t, p_t)
            elif has_k:
                k_t = torch.tensor(top_ks, dtype=torch.int32, device=device)
                toks = _fi_sampling.top_k_sampling_from_probs(probs, k_t)
            elif has_p:
                p_t = torch.tensor(top_ps, dtype=torch.float32, device=device)
                toks = _fi_sampling.top_p_sampling_from_probs(probs, p_t)
            else:
                toks = _fi_sampling.sampling_from_probs(probs)
            sampled.index_copy_(0, idx, toks.to(torch.long))

        for i in general_idx:
            probs_row = prepare_probs(logits[i : i + 1], params_list[i])
            sampled[i] = _sample_row_torch(probs_row, generators[i])

    if tp_group is not None and tp_group.world_size > 1:
        tp_group.broadcast(sampled, src=0)
    return sampled


class Sampler(nn.Module):
    """MRV2 Sampler owning `SamplingStates` and standard/fused TP sampling paths."""

    def __init__(
        self,
        max_num_reqs: int | None = None,
        device: torch.device | None = None,
        *,
        is_tp_leader: bool = True,
    ) -> None:
        super().__init__()
        self.sampling_states: SamplingStates | None = (
            SamplingStates(max_num_reqs, device, is_tp_leader=is_tp_leader)
            if (max_num_reqs is not None and device is not None)
            else None
        )
        self._rng_step = 1

    def add_request(self, req_index: int, sampling_params: SamplingParams) -> None:
        assert self.sampling_states is not None
        self.sampling_states.add_request(req_index, sampling_params)

    def remove_request(self, req_index: int) -> None:
        assert self.sampling_states is not None
        self.sampling_states.remove_request(req_index)

    def apply_staged_writes(self) -> None:
        if self.sampling_states is not None:
            self.sampling_states.apply_staged_writes()

    def sample_batch(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        lm_head: ParallelLMHead,
        prefill_len_gpu: torch.Tensor,
        input_buffers: InputBuffers,
        *,
        local_logits: torch.Tensor | None = None,
        precomputed_greedy: torch.Tensor | None = None,
        decode_mode: bool = False,
    ) -> SamplerOutput:
        """Sample one token per request in `input_batch` (non-final chunks masked to 0 on GPU)."""
        assert self.sampling_states is not None
        device = hidden_states.device
        b = input_batch.num_reqs
        if b == 0:
            empty_toks = torch.empty((0, 1), dtype=torch.long, device=device)
            empty_1d = torch.empty(0, dtype=torch.long, device=device)
            return SamplerOutput(empty_toks, empty_1d, empty_1d)

        states = self.sampling_states
        idx_np = input_batch.idx_mapping_np
        q_starts = input_batch.query_start_loc_np
        is_non_final = input_batch.is_prefilling_np & (
            (input_batch.num_computed_prefill_tokens_np + input_batch.num_scheduled_tokens)
            < input_batch.prefill_len_np
        )

        greedy_positions: list[int] = []
        stoch_positions: list[int] = []
        for i in range(b):
            if is_non_final[i]:
                continue
            p = states.params_by_idx[int(idx_np[i])]
            assert p is not None
            if p.is_greedy:
                greedy_positions.append(i)
            else:
                stoch_positions.append(i)

        contiguous_decode = (
            decode_mode
            and not input_batch.has_prefill
            and input_batch.num_draft_tokens == 0
            and b == input_batch.num_tokens
        )

        if contiguous_decode and precomputed_greedy is not None:
            sampled_1d = precomputed_greedy[:b].clone()
        elif decode_mode and precomputed_greedy is not None:
            sampled_1d = precomputed_greedy.index_select(0, input_batch.logits_indices)
        else:
            sampled_1d = torch.zeros(b, dtype=torch.long, device=device)
            if greedy_positions:
                g_rows = [int(q_starts[i + 1]) - 1 for i in greedy_positions]
                g_row_gpu = input_buffers.copy_row_indices_uva(g_rows)
                g_toks = lm_head.greedy(hidden_states.index_select(0, g_row_gpu))
                if len(greedy_positions) == b:
                    sampled_1d = g_toks
                else:
                    g_pos_gpu = input_buffers.copy_positions_uva(greedy_positions)
                    sampled_1d.index_copy_(0, g_pos_gpu, g_toks)

        if stoch_positions:
            tp = get_tp_group()
            params_list: list[SamplingParams] = []
            gens: list[torch.Generator | None] = []
            for i in stoch_positions:
                ridx = int(idx_np[i])
                p = states.params_by_idx[ridx]
                assert p is not None
                params_list.append(p)
                gens.append(states.generators_by_idx[ridx])

            if len(stoch_positions) == b and contiguous_decode:
                p0 = params_list[0]
                pure_uniform = (
                    all(g is None for g in gens)
                    and p0.temperature > 0.0
                    and p0.top_k <= 0
                    and all(
                        (p.temperature, p.top_k, p.top_p, p.min_p)
                        == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                        for p in params_list
                    )
                )
                if pure_uniform and local_logits is not None:
                    self._rng_step += 1
                    sampled_1d = tp_gumbel_sample_from_local_logits(
                        local_logits,
                        temperature=p0.temperature,
                        shard_start=lm_head.tp_rank * lm_head.shard_size,
                        vocab_size=lm_head.num_embeddings,
                        seed=self._rng_step,
                        tp_group=tp,
                        top_p=p0.top_p,
                        min_p=p0.min_p,
                    )
                else:
                    logits = (
                        lm_head.gather_from_shard(local_logits)
                        if local_logits is not None
                        else lm_head.compute_logits(hidden_states[:b])
                    )
                    sampled_1d = sample_from_logits(logits, params_list, gens, tp_group=tp)
            else:
                rows_for_stoch = [int(q_starts[i + 1]) - 1 for i in stoch_positions]
                row_gpu = input_buffers.copy_row_indices_uva(rows_for_stoch)
                logits = lm_head.compute_logits(hidden_states.index_select(0, row_gpu))
                tok_st = sample_from_logits(logits, params_list, gens, tp_group=tp)
                if len(stoch_positions) == b:
                    sampled_1d = tok_st
                else:
                    pos_gpu = input_buffers.copy_positions_uva(stoch_positions)
                    sampled_1d.index_copy_(0, pos_gpu, tok_st)

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_buffers.ones_reqs[:b],
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            prefill_len_gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled_1d.unsqueeze(1),
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def forward(
        self,
        logits: torch.Tensor,
        params_list: list[SamplingParams],
        generators: list[torch.Generator | None] | None = None,
        *,
        tp_group: GroupCoordinator | None = None,
    ) -> torch.Tensor:
        return sample_from_logits(logits, params_list, generators, tp_group=tp_group)
