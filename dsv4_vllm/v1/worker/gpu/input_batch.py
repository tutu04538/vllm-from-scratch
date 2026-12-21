"""MRV2 per-step InputBuffers, InputBatch & ExecuteModelState.

Mirrors `vllm/v1/worker/gpu/input_batch.py` + `ExecuteModelState` from `model_runner.py`.
Supports zero-CPU-sync GPU input construction for:
1. Pure decode / pure DSpark batches (reading `num_computed_tokens_gpu`,
   `last_sampled_tokens_gpu`, and `draft_tokens_gpu` directly on GPU).
2. Mixed prefill + decode (+ DSpark) batches (pinned staging for prefill rows +
   GPU-resident overwrite for in-flight decode/spec rows).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ...core.sched.output import SchedulerOutput
    from .dp_utils import BatchExecutionDescriptor


class InputBuffers:
    """Static pre-allocated GPU step buffers + pinned CPU staging (zero pageable H2D syncs)."""

    def __init__(self, max_tokens: int, max_requests: int, device: torch.device) -> None:
        self.device = device
        self.max_tokens = max_tokens
        self.input_ids = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_tokens, dtype=torch.int64, device=device)
        self.owners = torch.zeros(max_tokens, dtype=torch.long, device=device)
        self.is_padding = torch.ones(max_tokens, dtype=torch.bool, device=device)
        self.compress_scratch = torch.empty(
            (max_tokens, 512), dtype=torch.float32, device=device
        )

        # Pinned CPU staging buffers eliminate pageable H2D sync stalls.
        self._ids_pin = torch.empty(max_tokens, dtype=torch.int32, pin_memory=True)
        self._pos_pin = torch.empty(max_tokens, dtype=torch.int64, pin_memory=True)
        self._own_pin = torch.empty(max_tokens, dtype=torch.long, pin_memory=True)
        self._slots_pin = torch.empty(max_requests + 1, dtype=torch.long, pin_memory=True)
        self._row_idx_pin = torch.empty(max_tokens, dtype=torch.long, pin_memory=True)

    def prepare_dummy(self, padded_rows: int) -> None:
        if padded_rows > 0:
            self.input_ids[:padded_rows].zero_()
            self.positions[:padded_rows].zero_()
            self.owners[:padded_rows].zero_()
            self.is_padding[:padded_rows].fill_(True)

    def copy_slots_async(self, slots: list[int]) -> torch.Tensor:
        k = len(slots)
        if k == 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        self._slots_pin[:k].copy_(torch.tensor(slots, dtype=torch.long))
        return self._slots_pin[:k].to(self.device, non_blocking=True)

    def prepare_gpu_decode_step(
        self,
        slots_gpu: torch.Tensor,            # [B] int64
        num_computed_gpu: torch.Tensor,     # [max_reqs+1] int64
        last_sampled_gpu: torch.Tensor,     # [max_reqs+1] int32
        draft_tokens_gpu: torch.Tensor,     # [max_reqs+1, max_spec] int32
        k_spec: int,
        padded_rows: int,
    ) -> int:
        """Populate GPU buffers for uniform-K pure decode/DSpark with ZERO CPU sync."""
        b = int(slots_gpu.size(0))
        stride = 1 + k_spec
        active = b * stride
        if active > 0:
            ids_mat = self.input_ids[:active].view(b, stride)
            ids_mat[:, 0].copy_(last_sampled_gpu.index_select(0, slots_gpu))
            if k_spec > 0:
                ids_mat[:, 1:].copy_(
                    draft_tokens_gpu.index_select(0, slots_gpu)[:, :k_spec]
                )
            base_pos = num_computed_gpu.index_select(0, slots_gpu)
            offs = torch.arange(stride, device=self.device, dtype=torch.int64)
            self.positions[:active].view(b, stride).copy_(
                base_pos.unsqueeze(1) + offs.unsqueeze(0)
            )
            self.owners[:active].view(b, stride).copy_(
                slots_gpu.unsqueeze(1).expand(b, stride)
            )
            self.is_padding[:active].fill_(False)
        if active < padded_rows:
            self.input_ids[active:padded_rows].zero_()
            self.positions[active:padded_rows].zero_()
            self.owners[active:padded_rows].zero_()
            self.is_padding[active:padded_rows].fill_(True)
        return active

    def prepare_mixed_step(
        self,
        ids: list[int],
        positions: list[int],
        owners: list[int],
        padded_rows: int,
        *,
        gpu_decode_entries: list[tuple[int, int, int]] | None = None,
        num_computed_gpu: torch.Tensor | None = None,
        last_sampled_gpu: torch.Tensor | None = None,
        draft_tokens_gpu: torch.Tensor | None = None,
    ) -> int:
        """Populate GPU buffers for prefill/mixed batches, overlaying GPU async decode rows."""
        active = len(ids)
        if active > 0:
            for dst, pin, values in (
                (self.input_ids, self._ids_pin, ids),
                (self.positions, self._pos_pin, positions),
                (self.owners, self._own_pin, owners),
            ):
                pin[:active].copy_(torch.tensor(values, dtype=pin.dtype))
                dst[:active].copy_(pin[:active], non_blocking=True)

            # Overlay any in-flight async decode/spec requests directly from GPU state
            # (zero CPU sync even when prefill and async decode/DSpark are mixed!).
            if gpu_decode_entries:
                assert (
                    num_computed_gpu is not None
                    and last_sampled_gpu is not None
                    and draft_tokens_gpu is not None
                )
                # Vectorized batched GPU overlay: 2 bulk index ops instead of O(B) tiny kernels!
                b_rows: list[int] = []
                b_slots: list[int] = []
                d_rows: list[int] = []
                d_slots: list[int] = []
                d_kidx: list[int] = []
                p_rows: list[int] = []
                p_slots: list[int] = []
                p_offs: list[int] = []
                for row_off, slot, k_spec in gpu_decode_entries:
                    b_rows.append(row_off)
                    b_slots.append(slot)
                    p_rows.append(row_off)
                    p_slots.append(slot)
                    p_offs.append(0)
                    for j in range(1, 1 + k_spec):
                        d_rows.append(row_off + j)
                        d_slots.append(slot)
                        d_kidx.append(j - 1)
                        p_rows.append(row_off + j)
                        p_slots.append(slot)
                        p_offs.append(j)
                br_t = torch.tensor(b_rows, dtype=torch.long, device=self.device)
                bs_t = torch.tensor(b_slots, dtype=torch.long, device=self.device)
                self.input_ids.index_copy_(0, br_t, last_sampled_gpu.index_select(0, bs_t))
                if d_rows:
                    dr_t = torch.tensor(d_rows, dtype=torch.long, device=self.device)
                    ds_t = torch.tensor(d_slots, dtype=torch.long, device=self.device)
                    dk_t = torch.tensor(d_kidx, dtype=torch.long, device=self.device)
                    self.input_ids.index_copy_(0, dr_t, draft_tokens_gpu[ds_t, dk_t])
                pr_t = torch.tensor(p_rows, dtype=torch.long, device=self.device)
                ps_t = torch.tensor(p_slots, dtype=torch.long, device=self.device)
                po_t = torch.tensor(p_offs, dtype=torch.int64, device=self.device)
                self.positions.index_copy_(0, pr_t, num_computed_gpu.index_select(0, ps_t) + po_t)

            self.is_padding[:active].fill_(False)

        if active < padded_rows:
            self.input_ids[active:padded_rows].zero_()
            self.positions[active:padded_rows].zero_()
            self.owners[active:padded_rows].zero_()
            self.is_padding[active:padded_rows].fill_(True)
        return active


@dataclass
class ReqSpan:
    """Per-request layout slice within the current packed batch."""

    req_id: str
    slot: int
    offset: int          # Starting token row in `InputBuffers`
    count: int           # Total scheduled tokens (base + k_spec)
    start_pos: int       # Scheduler start pos (authoritative for prefill; GPU authoritative for async decode)
    k_spec: int          # Number of spec draft tokens attached (0 for prefill / non-spec)
    is_decode: bool      # True if decode/spec request (uses GPU state when available)
    is_final_chunk: bool # True if this request produces output tokens on this step
    has_gpu_state: bool  # True if true pos/bonus/draft live in GPU RequestState


@dataclass
class InputBatch:
    """Per-step batch metadata produced by `GPUModelRunner.prepare_inputs()`."""

    spans: list[ReqSpan]
    active_tokens: int
    padded_tokens: int
    pure_gpu_decode: bool
    uniform_k_spec: int | None
    sample_rows: list[int] | None  # None when every active row needs logits (pure decode/DSpark)
    prefill_indices: list[int] = field(default_factory=list)
    prefill_owners: list[int] = field(default_factory=list)
    prefill_positions: list[int] = field(default_factory=list)
    max_pos_hint: int = 2052


@dataclass
class ExecuteModelState:
    """State passed from `GPUModelRunner.execute_model()` to `sample_tokens()` (vLLM MRV2 mirror)."""

    scheduler_output: SchedulerOutput
    batch_desc: BatchExecutionDescriptor
    input_batch: InputBatch
