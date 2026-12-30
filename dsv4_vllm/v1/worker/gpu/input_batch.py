"""Pure MRV2 InputBuffers, InputBatch & Triton GPU input/post-update kernels.

Mirrors `vllm/v1/worker/gpu/input_batch.py` 1:1:
- `InputBuffers` owns pure GPU step tensors, preallocated hot-path helper buffers, and
  round-robin `UvaBufferPool`s for tiny per-request descriptors (`B <= max_requests`).
- `_prepare_inputs_kernel` (Triton): fills `input_ids`, `positions`, `owners`, and `is_padding`
  (including trailing CUDA-Graph/Eager padding rows) in ONE GPU kernel launch. Decides prefill
  vs GPU decode directly on GPU via `base_pos >= prefill_len` (zero CPU decode-state flags!).
- `_post_update_kernel` (Triton): mirrors upstream `post_update()`, updating
  `num_computed_tokens.gpu` and `last_sampled_tokens_gpu` (and optional DSpark propose inputs
  `out_new_pos` / `out_bonus_tok`) in ONE GPU kernel launch for non-final chunks, standard
  prefill/decode, and DSpark batches alike!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .buffer_utils import UvaBufferPool

if TYPE_CHECKING:
    from ...core.sched.output import SchedulerOutput
    from .dp_utils import BatchExecutionDescriptor


@triton.jit
def _prepare_inputs_kernel(
    # Output GPU step buffers
    input_ids_ptr,
    positions_ptr,
    owners_ptr,
    is_padding_ptr,
    # Per-request tiny UVA descriptors [num_reqs]
    slots_ptr,
    offsets_ptr,
    counts_ptr,
    k_specs_ptr,
    # Persistent RequestState tables (UVA all_token_ids & prefill_len + GPU decode state)
    all_token_ids_ptr,
    all_token_ids_stride,
    prefill_len_ptr,
    num_computed_ptr,
    last_sampled_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    # Batch bounds
    num_reqs,
    active_tokens,
    padded_tokens,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    # Last program block zeroes and marks trailing padding rows [active_tokens : padded_tokens].
    if pid == num_reqs:
        for i in range(active_tokens, padded_tokens, BLOCK_SIZE):
            idx = i + tl.arange(0, BLOCK_SIZE)
            mask = idx < padded_tokens
            tl.store(input_ids_ptr + idx, 0, mask=mask)
            tl.store(positions_ptr + idx, 0, mask=mask)
            tl.store(owners_ptr + idx, 0, mask=mask)
            tl.store(is_padding_ptr + idx, True, mask=mask)
        return

    slot = tl.load(slots_ptr + pid).to(tl.int64)
    row_start = tl.load(offsets_ptr + pid).to(tl.int64)
    count = tl.load(counts_ptr + pid).to(tl.int64)
    k_spec = tl.load(k_specs_ptr + pid).to(tl.int64)

    base_pos = tl.load(num_computed_ptr + slot)
    prefill_len = tl.load(prefill_len_ptr + slot).to(tl.int64)

    if base_pos >= prefill_len:
        # Pure GPU decode / DSpark verify (count == 1 + k_spec <= 8):
        # row 0 = bonus token from last_sampled_ptr[slot]; rows 1..k_spec = draft_tokens_ptr[slot, j-1]
        bonus = tl.load(last_sampled_ptr + slot)
        tl.store(input_ids_ptr + row_start, bonus)
        tl.store(positions_ptr + row_start, base_pos)
        tl.store(owners_ptr + row_start, slot)
        tl.store(is_padding_ptr + row_start, False)

        if k_spec > 0:
            draft_row_ptr = draft_tokens_ptr + slot * draft_tokens_stride
            j = tl.arange(0, 8)
            dmask = j < k_spec
            drafts = tl.load(draft_row_ptr + j, mask=dmask, other=0)
            dst_idx = row_start + 1 + j
            tl.store(input_ids_ptr + dst_idx, drafts, mask=dmask)
            tl.store(positions_ptr + dst_idx, base_pos + 1 + j, mask=dmask)
            tl.store(owners_ptr + dst_idx, slot, mask=dmask)
            tl.store(is_padding_ptr + dst_idx, False, mask=dmask)
    else:
        # Prefill chunk: read prompt tokens directly from UVA all_token_ids[slot, base_pos + block]!
        req_tok_ptr = all_token_ids_ptr + slot * all_token_ids_stride
        for i in range(0, count, BLOCK_SIZE):
            offs = i + tl.arange(0, BLOCK_SIZE)
            mask = offs < count
            toks = tl.load(req_tok_ptr + base_pos + offs, mask=mask, other=0)
            dst_idx = row_start + offs
            tl.store(input_ids_ptr + dst_idx, toks, mask=mask)
            tl.store(positions_ptr + dst_idx, base_pos + offs, mask=mask)
            tl.store(owners_ptr + dst_idx, slot, mask=mask)
            tl.store(is_padding_ptr + dst_idx, False, mask=mask)


@triton.jit
def _post_update_kernel(
    slots_ptr,
    counts_ptr,
    k_specs_ptr,
    num_computed_ptr,
    last_sampled_ptr,
    sampled_tokens_ptr,
    sampled_tokens_stride,
    num_sampled_ptr,
    out_new_pos_ptr,
    out_bonus_tok_ptr,
    UPDATE_SAMPLED: tl.constexpr,
    WRITE_PROPOSE_OUT: tl.constexpr,
):
    """Unified MRV2 post-step GPU state update mirroring upstream `_post_update_kernel`.

    Computes `delta = query_len - num_rejected` where `num_rejected = (k_spec + 1) - num_sampled`
    when `UPDATE_SAMPLED` is True (0 for prefill/standard decode, rejected draft count for DSpark)
    and `0` for non-final prefill chunks (`UPDATE_SAMPLED=False`).
    """
    pid = tl.program_id(0)
    slot = tl.load(slots_ptr + pid).to(tl.int64)
    query_len = tl.load(counts_ptr + pid).to(tl.int64)
    num_rejected = tl.cast(0, tl.int64)
    bonus_tok = tl.cast(0, tl.int64)

    if UPDATE_SAMPLED:
        num_sampled = tl.load(num_sampled_ptr + pid).to(tl.int64)
        if num_sampled > 0:
            bonus_tok = tl.load(
                sampled_tokens_ptr + pid * sampled_tokens_stride + num_sampled - 1
            ).to(tl.int64)
            tl.store(last_sampled_ptr + slot, bonus_tok.to(tl.int32))
            k_spec = tl.load(k_specs_ptr + pid).to(tl.int64)
            num_rejected = (k_spec + 1) - num_sampled

    cur = tl.load(num_computed_ptr + slot)
    new_pos = cur + (query_len - num_rejected)
    tl.store(num_computed_ptr + slot, new_pos)

    if WRITE_PROPOSE_OUT:
        tl.store(out_new_pos_ptr + pid, new_pos)
        tl.store(out_bonus_tok_ptr + pid, bonus_tok)


class InputBuffers:
    """Preallocated pure-GPU step buffers + multi-buffered UVA metadata pools (1:1 vLLM MRV2)."""

    def __init__(self, max_tokens: int, max_requests: int, device: torch.device) -> None:
        self.max_tokens = max_tokens
        self.max_requests = max_requests
        self.device = device

        # GPU step buffers preserved at fixed addresses for CUDA Graph capture & replay.
        self.input_ids = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_tokens, dtype=torch.int64, device=device)
        self.owners = torch.zeros(max_tokens, dtype=torch.long, device=device)
        self.is_padding = torch.ones(max_tokens, dtype=torch.bool, device=device)
        self.compress_scratch = torch.empty(
            (max_tokens, 512), dtype=torch.float32, device=device
        )

        # Preallocated hot-path helper buffers (zero per-step GPU tensor mallocs).
        req_cap = max(1, max_requests)
        self.ones_reqs = torch.ones(req_cap, dtype=torch.long, device=device)
        self.zeros_reqs = torch.zeros(req_cap, dtype=torch.long, device=device)
        self.zeros_reqs_i32 = torch.zeros(req_cap, dtype=torch.int32, device=device)
        self.propose_new_pos = torch.empty(req_cap, dtype=torch.int64, device=device)
        self.propose_bonus_tok = torch.empty(req_cap, dtype=torch.long, device=device)

        # Round-robin multi-buffered UVA pools (depth >= 4 * batch_queue_size) for tiny metadata.
        cap = max(16, max_requests + 1)
        self._slots_pool = UvaBufferPool(cap, torch.int32, device)
        self._slots64_pool = UvaBufferPool(cap, torch.int64, device, max_concurrency=8)
        self._offsets_pool = UvaBufferPool(cap, torch.int32, device)
        self._counts_pool = UvaBufferPool(cap, torch.int32, device)
        self._kspecs_pool = UvaBufferPool(cap, torch.int32, device)

        # Dedicated pools for post_update (may fire twice in a step: non-final + final).
        self._post_slots_pool = UvaBufferPool(cap, torch.int32, device, max_concurrency=8)
        self._post_counts_pool = UvaBufferPool(cap, torch.int32, device, max_concurrency=8)
        self._post_kspecs_pool = UvaBufferPool(cap, torch.int32, device, max_concurrency=8)

        # Dedicated pools for sampling row/position indices (may fire twice in mixed greedy+stoch).
        self._row_idx_pool = UvaBufferPool(max_tokens, torch.int64, device, max_concurrency=8)
        self._pos_idx_pool = UvaBufferPool(cap, torch.int64, device, max_concurrency=8)

    def copy_slots_uva(self, slots: list[int]) -> torch.Tensor:
        """Return a race-free UVA int64 GPU view of per-req slot indices."""
        if not slots:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        return self._slots64_pool.copy_to_uva(slots)

    def copy_row_indices_uva(self, indices: list[int]) -> torch.Tensor:
        if not indices:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        return self._row_idx_pool.copy_to_uva(indices)

    def copy_positions_uva(self, positions: list[int]) -> torch.Tensor:
        if not positions:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        return self._pos_idx_pool.copy_to_uva(positions)

    def prepare_dummy(self, padded_rows: int) -> None:
        if padded_rows > 0:
            self.input_ids[:padded_rows].zero_()
            self.positions[:padded_rows].zero_()
            self.owners[:padded_rows].zero_()
            self.is_padding[:padded_rows].fill_(True)

    def prepare_inputs_gpu(
        self,
        *,
        slots: list[int],
        offsets: list[int],
        counts: list[int],
        k_specs: list[int],
        active_tokens: int,
        padded_tokens: int,
        all_token_ids_uva: torch.Tensor,
        prefill_len_uva: torch.Tensor,
        num_computed_gpu: torch.Tensor,
        last_sampled_gpu: torch.Tensor,
        draft_tokens_gpu: torch.Tensor,
    ) -> None:
        """Populate GPU step buffers in ONE Triton kernel launch (zero CPU token slicing!)."""
        num_reqs = len(slots)
        if num_reqs == 0:
            self.prepare_dummy(padded_tokens)
            return
        slots_u = self._slots_pool.copy_to_uva(slots)
        offsets_u = self._offsets_pool.copy_to_uva(offsets)
        counts_u = self._counts_pool.copy_to_uva(counts)
        kspecs_u = self._kspecs_pool.copy_to_uva(k_specs)

        _prepare_inputs_kernel[(num_reqs + 1,)](
            self.input_ids,
            self.positions,
            self.owners,
            self.is_padding,
            slots_u,
            offsets_u,
            counts_u,
            kspecs_u,
            all_token_ids_uva,
            all_token_ids_uva.stride(0),
            prefill_len_uva,
            num_computed_gpu,
            last_sampled_gpu,
            draft_tokens_gpu,
            draft_tokens_gpu.stride(0),
            num_reqs,
            active_tokens,
            padded_tokens,
            BLOCK_SIZE=1024,
        )

    def post_update(
        self,
        *,
        slots: list[int],
        counts: list[int],
        k_specs: list[int] | None,
        num_computed_gpu: torch.Tensor,
        last_sampled_gpu: torch.Tensor,
        sampled_tokens: torch.Tensor | None = None,
        num_sampled: torch.Tensor | None = None,
        return_propose_out: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Update GPU RequestState in ONE fused Triton kernel launch (mirrors upstream `post_update`)."""
        num_reqs = len(slots)
        if num_reqs == 0:
            if return_propose_out:
                return self.propose_new_pos[:0], self.propose_bonus_tok[:0]
            return None

        slots_u = self._post_slots_pool.copy_to_uva(slots)
        counts_u = self._post_counts_pool.copy_to_uva(counts)
        update_sampled = sampled_tokens is not None and num_sampled is not None
        kspecs_u = (
            self._post_kspecs_pool.copy_to_uva(k_specs)
            if (update_sampled and k_specs is not None)
            else self.zeros_reqs_i32
        )
        if update_sampled:
            assert sampled_tokens is not None and num_sampled is not None
            if sampled_tokens.dim() == 1:
                sampled_2d = sampled_tokens.unsqueeze(1)
            else:
                sampled_2d = sampled_tokens
            sampled_stride = sampled_2d.stride(0)
        else:
            sampled_2d = self.ones_reqs
            sampled_stride = 1

        out_new_pos = self.propose_new_pos[:num_reqs]
        out_bonus_tok = self.propose_bonus_tok[:num_reqs]

        _post_update_kernel[(num_reqs,)](
            slots_u,
            counts_u,
            kspecs_u,
            num_computed_gpu,
            last_sampled_gpu,
            sampled_2d,
            sampled_stride,
            num_sampled if update_sampled else self.zeros_reqs,
            out_new_pos,
            out_bonus_tok,
            UPDATE_SAMPLED=update_sampled,
            WRITE_PROPOSE_OUT=return_propose_out,
            num_warps=1,
        )
        if return_propose_out:
            return out_new_pos, out_bonus_tok
        return None


@dataclass
class ReqSpan:
    """Per-request layout slice within the current packed batch."""

    req_id: str
    slot: int
    offset: int
    count: int
    start_pos: int
    k_spec: int
    is_decode: bool
    is_final_chunk: bool


@dataclass
class InputBatch:
    """Per-step batch metadata produced by `GPUModelRunner.prepare_inputs()`."""

    spans: list[ReqSpan]
    active_tokens: int
    padded_tokens: int
    uniform_k_spec: int | None
    has_prefill: bool
    max_seq_len_upper_bound: int = 0


@dataclass
class ExecuteModelState:
    """State passed from `GPUModelRunner.execute_model()` to `sample_tokens()` (vLLM MRV2 mirror)."""

    scheduler_output: SchedulerOutput
    batch_desc: BatchExecutionDescriptor
    input_batch: InputBatch
