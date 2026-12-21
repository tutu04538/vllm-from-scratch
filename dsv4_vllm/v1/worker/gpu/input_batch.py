"""Pure MRV2 InputBuffers, InputBatch & Triton GPU input preparation.

Mirrors `vllm/v1/worker/gpu/input_batch.py` 1:1 (without unneeded `query_start_loc` bloat):
- `InputBuffers` owns ONLY pure GPU step tensors + round-robin `UvaBufferPool`s for tiny
  per-request descriptors (`B <= max_requests`). ZERO CPU token/position/owner list building!
- `_prepare_inputs_kernel` (Triton): fills `input_ids`, `positions`, `owners`, and `is_padding`
  (including trailing CUDA-Graph/Eager padding rows) in ONE GPU kernel launch for ALL batch types:
  pure decode, pure DSpark, chunked prefill, and mixed prefill+decode+DSpark!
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
    use_gpu_decode_ptr,
    # Persistent RequestState tables (UVA all_token_ids + GPU decode state)
    all_token_ids_ptr,
    all_token_ids_stride,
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
    use_gpu_decode = tl.load(use_gpu_decode_ptr + pid)

    base_pos = tl.load(num_computed_ptr + slot)

    if use_gpu_decode != 0:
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


class InputBuffers:
    """Pure GPU step buffers + round-robin UVA descriptor pools (zero CPU token staging!)."""

    def __init__(self, max_tokens: int, max_requests: int, device: torch.device) -> None:
        self.device = device
        self.max_tokens = max_tokens
        self.max_requests = max_requests

        # Pure GPU step buffers (exact vLLM MRV2 InputBuffers!).
        self.input_ids = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_tokens, dtype=torch.int64, device=device)
        self.owners = torch.zeros(max_tokens, dtype=torch.long, device=device)
        self.is_padding = torch.ones(max_tokens, dtype=torch.bool, device=device)
        self.compress_scratch = torch.empty(
            (max_tokens, 512), dtype=torch.float32, device=device
        )

        # Round-robin multi-buffered UVA pools (depth=4 >= batch_queue_size=2) for tiny per-req metadata.
        cap = max(16, max_requests + 1)
        self._slots_pool = UvaBufferPool(cap, torch.int32, device)
        self._slots64_pool = UvaBufferPool(cap, torch.int64, device)
        self._offsets_pool = UvaBufferPool(cap, torch.int32, device)
        self._counts_pool = UvaBufferPool(cap, torch.int32, device)
        self._kspecs_pool = UvaBufferPool(cap, torch.int32, device)
        self._decode_flag_pool = UvaBufferPool(cap, torch.int32, device)
        self._row_idx_pool = UvaBufferPool(max_tokens, torch.int64, device)

    def copy_slots_uva(self, slots: list[int]) -> torch.Tensor:
        """Return a race-free UVA int64 GPU view of per-req slot indices."""
        if not slots:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        return self._slots64_pool.copy_to_uva(slots)

    def copy_row_indices_uva(self, indices: list[int]) -> torch.Tensor:
        if not indices:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        return self._row_idx_pool.copy_to_uva(indices)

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
        use_gpu_decode: list[int],
        active_tokens: int,
        padded_tokens: int,
        all_token_ids_uva: torch.Tensor,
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
        decode_u = self._decode_flag_pool.copy_to_uva(use_gpu_decode)

        _prepare_inputs_kernel[(num_reqs + 1,)](
            self.input_ids,
            self.positions,
            self.owners,
            self.is_padding,
            slots_u,
            offsets_u,
            counts_u,
            kspecs_u,
            decode_u,
            all_token_ids_uva,
            all_token_ids_uva.stride(0),
            num_computed_gpu,
            last_sampled_gpu,
            draft_tokens_gpu,
            draft_tokens_gpu.stride(0),
            num_reqs,
            active_tokens,
            padded_tokens,
            BLOCK_SIZE=1024,
        )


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
    has_gpu_state: bool


@dataclass
class InputBatch:
    """Per-step batch metadata produced by `GPUModelRunner.prepare_inputs()`."""

    spans: list[ReqSpan]
    active_tokens: int
    padded_tokens: int
    uniform_k_spec: int | None
    sample_rows: list[int] | None  # None when every active row needs logits (pure decode/DSpark)
    has_prefill: bool
    max_pos_hint: int = 2052


@dataclass
class ExecuteModelState:
    """State passed from `GPUModelRunner.execute_model()` to `sample_tokens()` (vLLM MRV2 mirror)."""

    scheduler_output: SchedulerOutput
    batch_desc: BatchExecutionDescriptor
    input_batch: InputBatch
