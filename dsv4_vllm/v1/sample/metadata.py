"""One packed descriptor for normal, prefilling and speculative MRV2 requests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

from ...kernels.fused_rejection_sample import SamplingRows
from ..worker.gpu.input_batch import InputBatch
from .states import SamplingStates


@triton.jit
def _expand_rows(
    cu, slots, lengths, prompts, ids, indices,
    temp_table, p_table, min_table, k_table, seed_table,
    drafts, positions, seeds, temperatures, top_p, min_p, top_k,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    slot = tl.load(slots + req)
    start = tl.load(cu + req)
    end = tl.load(cu + req + 1)
    row = start + tl.arange(0, BLOCK)
    valid = row < end
    # The anchor precedes draft 0. Never read across the CSR boundary.
    verify = row + 1 < end
    src = tl.load(indices + row + 1, verify, 0)
    draft = tl.load(ids + src, verify, -1)
    tl.store(drafts + row, draft, valid)
    # Absolute predicted token position. seq_lens is GPU-exact after post_update,
    # including rolled-back speculation and replay of a preempted prefix.
    pos = tl.load(lengths + req).to(tl.int64) - (end - 1 - row)
    tl.store(positions + row, pos, valid)
    tl.store(seeds + row, tl.load(seed_table + slot), valid)
    # Intermediate chunks in a mixed batch have no sample and consume no RNG.
    active = tl.load(lengths + req) >= tl.load(prompts + slot)
    temp = tl.load(temp_table + slot)
    tl.store(temperatures + row, tl.where(active, temp, 0.0), valid)
    tl.store(top_p + row, tl.where(active, tl.load(p_table + slot), 1.0), valid)
    tl.store(min_p + row, tl.load(min_table + slot), valid)
    tl.store(top_k + row, tl.load(k_table + slot), valid)


@dataclass
class SamplingMetadata:
    """Host flags select collective sequences. All token indexing stays on device."""

    cu: torch.Tensor
    width: int
    rows: SamplingRows | None  # pure greedy needs only CSR and input token IDs

    @classmethod
    def build(
        cls, batch: InputBatch, states: SamplingStates, prefill_len: torch.Tensor
    ) -> SamplingMetadata:
        slots = batch.idx_mapping_np
        offsets = batch.cu_num_logits_np
        n = int(offsets[-1])
        width = 1 if n == batch.num_reqs else int(np.diff(offsets).max())
        greedy = not states.temperature.np[slots].any()
        if greedy:
            return cls(batch.cu_num_logits, width, None)

        states.apply_staged_writes()
        device = batch.input_ids.device
        drafts, positions, seeds, top_k = torch.empty((4, n), device=device, dtype=torch.long)
        temperatures, top_p, min_p = torch.empty((3, n), device=device, dtype=torch.float64)
        _expand_rows[(batch.num_reqs,)](
            batch.cu_num_logits, batch.idx_mapping, batch.seq_lens, prefill_len,
            batch.input_ids, batch.logits_indices,
            states.temperature.gpu, states.top_p.gpu, states.min_p.gpu,
            states.top_k.gpu, states.seeds.gpu,
            drafts, positions, seeds, temperatures, top_p, min_p, top_k,
            BLOCK=triton.next_power_of_2(width), num_warps=1,
        )
        rows = SamplingRows(
            drafts, positions, seeds, temperatures, top_p, min_p, top_k,
            bool((states.top_p.np[slots] < 1).any()),
            bool((states.min_p.np[slots] > 0).any()),
            int(states.top_k.np[slots].max()),
        )
        return cls(batch.cu_num_logits, width, rows)
