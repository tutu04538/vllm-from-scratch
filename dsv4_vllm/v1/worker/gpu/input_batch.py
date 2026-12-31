"""Pure MRV2 InputBuffers, BatchReqState, InputBatch & Triton kernels.

Mirrors `vllm/v1/worker/gpu/input_batch.py` 1:1:
- `BatchReqState` + `sort_batch_req_ids()`: exact upstream CPU batch state ordering
  (decode/spec -> prefill), zero custom `ReqSpan` abstraction.
- `InputBatch`: exact upstream fields (`idx_mapping`, `query_start_loc`, `seq_lens`,
  `seq_lens_cpu_upper_bound`, `logits_indices`, `cu_num_logits`, `input_ids`, `positions`, ...).
- `_prepare_inputs_kernel` (Triton): populates `input_ids`, `positions`, `owners`, `is_padding`,
  `seq_lens`, AND `logits_indices` in ONE GPU kernel launch, choosing prefill vs decode directly
  via `base_pos >= prefill_len`.
- `_get_num_sampled_and_rejected_kernel` (Triton): exact upstream non-final chunk masking
  (`seq_len < prefill_len -> num_sampled = 0, num_rejected = 0`).
- `_post_update_kernel` (Triton): exact upstream GPU state post-update
  (`delta = query_len - num_rejected`, updates `num_computed_tokens` and `last_sampled_tokens`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from .buffer_utils import UvaBufferPool

if TYPE_CHECKING:
    from .dp_utils import BatchExecutionDescriptor


class BatchReqState(NamedTuple):
    """CPU request state for a scheduled batch in sorted batch order (1:1 upstream)."""

    req_ids: list[str]
    num_scheduled_tokens: np.ndarray  # [num_reqs] int32
    num_tokens: int
    idx_mapping_np: np.ndarray  # [num_reqs] intp
    prefill_len_np: np.ndarray  # [num_reqs] int32
    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs] int32
    is_prefilling_np: np.ndarray  # [num_reqs] bool
    has_prefill: bool


def sort_batch_req_ids(
    num_tokens_per_req: dict[str, int],
    draft_tokens: dict[str, list[int]],
    decode_query_len: int,
) -> list[str]:
    """Order verification/decode -> short_extend -> prefill (exact upstream `sort_batch_req_ids`)."""
    active_ids = [rid for rid, cnt in num_tokens_per_req.items() if cnt > 0]
    return sorted(
        active_ids,
        key=lambda r: (
            not draft_tokens.get(r),
            (num := num_tokens_per_req[r]) != decode_query_len,
            num,
        ),
    )


@triton.jit
def _prepare_inputs_kernel(
    # Output GPU step buffers
    input_ids_ptr,
    positions_ptr,
    owners_ptr,
    is_padding_ptr,
    seq_lens_ptr,
    logits_indices_ptr,
    # Per-request upstream CSR descriptors
    idx_mapping_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    # Persistent RequestState tables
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
    LOGITS_BLOCK: tl.constexpr,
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

    req_idx = tl.load(idx_mapping_ptr + pid).to(tl.int64)
    query_start = tl.load(query_start_loc_ptr + pid).to(tl.int64)
    query_end = tl.load(query_start_loc_ptr + pid + 1).to(tl.int64)
    query_len = query_end - query_start

    logits_start = tl.load(cu_num_logits_ptr + pid).to(tl.int64)
    logits_end = tl.load(cu_num_logits_ptr + pid + 1).to(tl.int64)
    num_logits = logits_end - logits_start
    num_drafts = num_logits - 1

    base_pos = tl.load(num_computed_ptr + req_idx)
    prefill_len = tl.load(prefill_len_ptr + req_idx).to(tl.int64)
    seq_len = base_pos + query_len
    tl.store(seq_lens_ptr + pid, seq_len.to(tl.int32))

    # Populate logits_indices: trailing `num_logits` rows of this request's query slice.
    lj = tl.arange(0, LOGITS_BLOCK)
    lmask = lj < num_logits
    tl.store(logits_indices_ptr + logits_start + lj, query_end - num_logits + lj, mask=lmask)

    if base_pos >= prefill_len:
        # Pure GPU decode / DSpark verify (query_len == 1 + num_drafts <= LOGITS_BLOCK):
        bonus = tl.load(last_sampled_ptr + req_idx)
        tl.store(input_ids_ptr + query_start, bonus)
        tl.store(positions_ptr + query_start, base_pos)
        tl.store(owners_ptr + query_start, req_idx)
        tl.store(is_padding_ptr + query_start, False)

        if num_drafts > 0:
            draft_row_ptr = draft_tokens_ptr + req_idx * draft_tokens_stride
            dmask = lj < num_drafts
            drafts = tl.load(draft_row_ptr + lj, mask=dmask, other=0)
            dst_idx = query_start + 1 + lj
            tl.store(input_ids_ptr + dst_idx, drafts, mask=dmask)
            tl.store(positions_ptr + dst_idx, base_pos + 1 + lj, mask=dmask)
            tl.store(owners_ptr + dst_idx, req_idx, mask=dmask)
            tl.store(is_padding_ptr + dst_idx, False, mask=dmask)
    else:
        # Prefill chunk: read prompt tokens directly from UVA all_token_ids[req_idx, base_pos + offs].
        req_tok_ptr = all_token_ids_ptr + req_idx * all_token_ids_stride
        for i in range(0, query_len, BLOCK_SIZE):
            offs = i + tl.arange(0, BLOCK_SIZE)
            mask = offs < query_len
            toks = tl.load(req_tok_ptr + base_pos + offs, mask=mask, other=0)
            dst_idx = query_start + offs
            tl.store(input_ids_ptr + dst_idx, toks, mask=mask)
            tl.store(positions_ptr + dst_idx, base_pos + offs, mask=mask)
            tl.store(owners_ptr + dst_idx, req_idx, mask=mask)
            tl.store(is_padding_ptr + dst_idx, False, mask=mask)


@triton.jit
def _get_num_sampled_and_rejected_kernel(
    num_sampled_ptr,
    num_rejected_ptr,
    seq_lens_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
):
    """Exact upstream `_get_num_sampled_and_rejected_kernel` (masks non-final prefill chunks)."""
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + batch_idx).to(tl.int64)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx).to(tl.int64)
    is_chunked_prefilling = seq_len < prefill_len

    num_sampled = tl.load(num_sampled_ptr + batch_idx).to(tl.int64)
    num_sampled = tl.where(is_chunked_prefilling, 0, num_sampled)
    tl.store(num_sampled_ptr + batch_idx, num_sampled)

    logits_start = tl.load(cu_num_logits_ptr + batch_idx).to(tl.int64)
    logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1).to(tl.int64)
    num_logits = logits_end - logits_start

    num_rejected = num_logits - num_sampled
    num_rejected = tl.where(is_chunked_prefilling, 0, num_rejected)
    tl.store(num_rejected_ptr + batch_idx, num_rejected)


def get_num_sampled_and_rejected(
    num_sampled: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
    *,
    out_num_sampled: torch.Tensor | None = None,
    out_num_rejected: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute final `(num_sampled, num_rejected)` masking non-final prefill chunks on GPU."""
    num_reqs = idx_mapping.shape[0]
    ns = out_num_sampled if out_num_sampled is not None else num_sampled.clone()
    if ns.data_ptr() != num_sampled.data_ptr():
        ns.copy_(num_sampled)
    nr = (
        out_num_rejected
        if out_num_rejected is not None
        else torch.empty(num_reqs, dtype=torch.int64, device=num_sampled.device)
    )
    if num_reqs > 0:
        _get_num_sampled_and_rejected_kernel[(num_reqs,)](
            ns,
            nr,
            seq_lens,
            cu_num_logits,
            idx_mapping,
            prefill_len,
            num_warps=1,
        )
    return ns, nr


@triton.jit
def _post_update_kernel(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    sampled_tokens_ptr,
    sampled_tokens_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
):
    """Exact upstream `_post_update_kernel`: updates `last_sampled_tokens` and `num_computed_tokens`."""
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx).to(tl.int64)
    if req_state_idx <= 0:
        return

    num_sampled = tl.load(num_sampled_ptr + batch_idx).to(tl.int64)
    if num_sampled > 0:
        token_id = tl.load(
            sampled_tokens_ptr + batch_idx * sampled_tokens_stride + num_sampled - 1
        )
        tl.store(last_sampled_tokens_ptr + req_state_idx, token_id.to(tl.int32))

    query_start = tl.load(query_start_loc_ptr + batch_idx).to(tl.int64)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1).to(tl.int64)
    query_len = query_end - query_start
    num_rejected = tl.load(num_rejected_ptr + batch_idx).to(tl.int64)

    computed_delta = query_len - num_rejected
    if computed_delta != 0:
        cur = tl.load(num_computed_tokens_ptr + req_state_idx)
        tl.store(num_computed_tokens_ptr + req_state_idx, cur + computed_delta)


def post_update(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    sampled_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Unified single-launch GPU state post-update mirroring upstream `post_update()`."""
    num_reqs = idx_mapping.shape[0]
    if num_reqs == 0:
        return
    sampled_2d = sampled_tokens.unsqueeze(1) if sampled_tokens.dim() == 1 else sampled_tokens
    _post_update_kernel[(num_reqs,)](
        idx_mapping,
        num_computed_tokens,
        last_sampled_tokens,
        sampled_2d,
        sampled_2d.stride(0),
        num_sampled,
        num_rejected,
        query_start_loc,
        num_warps=1,
    )


class InputBuffers:
    """Preallocated pure-GPU step buffers + multi-buffered UVA pools (1:1 vLLM MRV2)."""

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

        # Upstream MRV2 per-request step buffers.
        req_cap = max(1, max_requests)
        self.seq_lens = torch.zeros(req_cap, dtype=torch.int32, device=device)
        self.logits_indices = torch.zeros(max_tokens, dtype=torch.int64, device=device)

        # Preallocated hot-path helper buffers (zero per-step GPU tensor mallocs).
        self.ones_reqs = torch.ones(req_cap, dtype=torch.int64, device=device)
        self.zeros_reqs = torch.zeros(req_cap, dtype=torch.int64, device=device)

        # Round-robin multi-buffered UVA pools (depth=8 >= 4 * batch_queue_size).
        cap = max(16, max_requests + 1)
        self._idx_mapping_pool = UvaBufferPool(cap, torch.int64, device, max_concurrency=8)
        self._query_start_loc_pool = UvaBufferPool(cap + 1, torch.int32, device, max_concurrency=8)
        self._cu_num_logits_pool = UvaBufferPool(cap + 1, torch.int32, device, max_concurrency=8)
        self._row_idx_pool = UvaBufferPool(max_tokens, torch.int64, device, max_concurrency=16)
        self._pos_idx_pool = UvaBufferPool(cap, torch.int64, device, max_concurrency=16)

    def copy_idx_mapping_uva(self, idx_mapping_np: np.ndarray) -> torch.Tensor:
        if idx_mapping_np.size == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        return self._idx_mapping_pool.copy_to_uva(idx_mapping_np)

    def copy_query_start_loc_uva(self, query_start_loc_np: np.ndarray) -> torch.Tensor:
        return self._query_start_loc_pool.copy_to_uva(query_start_loc_np)

    def copy_cu_num_logits_uva(self, cu_num_logits_np: np.ndarray) -> torch.Tensor:
        return self._cu_num_logits_pool.copy_to_uva(cu_num_logits_np)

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
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        cu_num_logits: torch.Tensor,
        active_tokens: int,
        padded_tokens: int,
        total_num_logits: int,
        all_token_ids_uva: torch.Tensor,
        prefill_len_uva: torch.Tensor,
        num_computed_gpu: torch.Tensor,
        last_sampled_gpu: torch.Tensor,
        draft_tokens_gpu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Populate GPU step buffers + `seq_lens` + `logits_indices` in ONE Triton launch."""
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs == 0:
            self.prepare_dummy(padded_tokens)
            return self.seq_lens[:0], self.logits_indices[:0]

        _prepare_inputs_kernel[(num_reqs + 1,)](
            self.input_ids,
            self.positions,
            self.owners,
            self.is_padding,
            self.seq_lens,
            self.logits_indices,
            idx_mapping,
            query_start_loc,
            cu_num_logits,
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
            LOGITS_BLOCK=8,
        )
        return self.seq_lens[:num_reqs], self.logits_indices[:total_num_logits]


@dataclass
class InputBatch:
    """Per-step batch metadata mirroring upstream `vllm/v1/worker/gpu/input_batch.py::InputBatch`."""

    req_ids: list[str]
    num_reqs: int

    # [num_reqs] batch_idx -> req_state_idx
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray

    # [num_reqs] scheduled token counts
    num_scheduled_tokens: np.ndarray
    num_tokens: int
    num_tokens_after_padding: int

    # Speculative draft counts
    num_draft_tokens: int
    num_draft_tokens_per_req: np.ndarray | None

    # [num_reqs + 1] CSR offsets into packed token tensors
    query_start_loc: torch.Tensor
    query_start_loc_np: np.ndarray

    # [num_reqs] post-step sequence lengths (GPU exact + CPU optimistic upper bound)
    seq_lens: torch.Tensor
    seq_lens_cpu_upper_bound: torch.Tensor

    # Per-req CPU prefill tracking (exact upstream fields)
    num_computed_tokens_np: np.ndarray
    prefill_len_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    is_prefilling_np: np.ndarray
    has_prefill: bool

    # [num_tokens_after_padding] packed GPU step tensors
    input_ids: torch.Tensor
    positions: torch.Tensor
    owners: torch.Tensor
    is_padding: torch.Tensor

    # [total_num_logits] & [num_reqs + 1] logit gather descriptors
    logits_indices: torch.Tensor
    cu_num_logits: torch.Tensor
    cu_num_logits_np: np.ndarray

    @property
    def max_seq_len_upper_bound(self) -> int:
        if self.num_reqs == 0:
            return 0
        return int(self.seq_lens_cpu_upper_bound.max().item())

    @classmethod
    def make_dummy(
        cls,
        num_tokens: int,
        input_buffers: InputBuffers,
    ) -> "InputBatch":
        """Create an empty/dummy `InputBatch` for DP lockstep dummy forwards (upstream mirror)."""
        input_buffers.prepare_dummy(num_tokens)
        device = input_buffers.device
        empty_i64 = torch.empty(0, dtype=torch.int64, device=device)
        empty_i32_np = np.empty(0, dtype=np.int32)
        zero_csr_np = np.zeros(1, dtype=np.int32)
        zero_csr = input_buffers.copy_query_start_loc_uva(zero_csr_np)
        return cls(
            req_ids=[],
            num_reqs=0,
            idx_mapping=empty_i64,
            idx_mapping_np=np.empty(0, dtype=np.intp),
            num_scheduled_tokens=empty_i32_np,
            num_tokens=0,
            num_tokens_after_padding=num_tokens,
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            query_start_loc=zero_csr,
            query_start_loc_np=zero_csr_np,
            seq_lens=input_buffers.seq_lens[:0],
            seq_lens_cpu_upper_bound=torch.empty(0, dtype=torch.int32),
            num_computed_tokens_np=empty_i32_np,
            prefill_len_np=empty_i32_np,
            num_computed_prefill_tokens_np=empty_i32_np,
            is_prefilling_np=np.empty(0, dtype=np.bool_),
            has_prefill=False,
            input_ids=input_buffers.input_ids[:num_tokens],
            positions=input_buffers.positions[:num_tokens],
            owners=input_buffers.owners[:num_tokens],
            is_padding=input_buffers.is_padding[:num_tokens],
            logits_indices=input_buffers.logits_indices[:0],
            cu_num_logits=zero_csr,
            cu_num_logits_np=zero_csr_np,
        )


@dataclass
class ExecuteModelState:
    """State passed from `GPUModelRunner.execute_model()` to `sample_tokens()` (1:1 upstream)."""

    input_batch: InputBatch
    batch_desc: BatchExecutionDescriptor
    hidden_states: torch.Tensor
    aux_hidden_states: torch.Tensor | None = None
    attn_metadata: Any = None
