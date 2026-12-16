"""MRV2 per-step InputBuffers & InputBatch mirroring `vllm/v1/worker/gpu/input_batch.py`."""

from __future__ import annotations

from dataclasses import dataclass

import torch


class InputBuffers:
    """Static pre-allocated GPU step buffers + pinned CPU staging (zero pageable H2D syncs)."""

    def __init__(self, max_tokens: int, device: torch.device) -> None:
        self.device = device
        self.max_tokens = max_tokens
        self.input_ids = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_tokens, dtype=torch.int64, device=device)
        self.owners = torch.zeros(max_tokens, dtype=torch.long, device=device)
        self.is_padding = torch.ones(max_tokens, dtype=torch.bool, device=device)
        self.compress_scratch = torch.empty(
            (max_tokens, 512), dtype=torch.float32, device=device
        )
        # Pre-allocated pinned CPU staging buffers eliminate pageable H2D sync stalls
        # on both Decode and large Prefill (budget up to 8192) steps.
        self._ids_pin = torch.empty(max_tokens, dtype=torch.int32, pin_memory=True)
        self._pos_pin = torch.empty(max_tokens, dtype=torch.int64, pin_memory=True)
        self._own_pin = torch.empty(max_tokens, dtype=torch.long, pin_memory=True)
        self._src_idx_pin = torch.empty(max_tokens, dtype=torch.long, pin_memory=True)
        self._dst_idx_pin = torch.empty(max_tokens, dtype=torch.long, pin_memory=True)

    def prepare_step(
        self,
        ids: list[int],
        positions: list[int],
        owners: list[int],
        padded_rows: int,
        sampled_buf: torch.Tensor,
        *,
        previous_rows: dict[int, int] | None = None,
    ) -> None:
        active = len(ids)
        if active:
            for dst, pin, values in (
                (self.input_ids, self._ids_pin, ids),
                (self.positions, self._pos_pin, positions),
                (self.owners, self._own_pin, owners),
            ):
                pin[:active].copy_(torch.tensor(values, dtype=pin.dtype))
                dst[:active].copy_(pin[:active], non_blocking=True)
                if active < padded_rows:
                    dst[active:padded_rows].zero_()
        elif padded_rows:
            self.input_ids[:padded_rows].zero_()
            self.positions[:padded_rows].zero_()
            self.owners[:padded_rows].zero_()

        if previous_rows:
            # Zero-barrier MRV2 async lookahead: copy previous GPU sampled token
            # directly into current step input_ids on GPU with no CPU sync.
            k = len(previous_rows)
            self._src_idx_pin[:k].copy_(
                torch.tensor(list(previous_rows.values()), dtype=torch.long)
            )
            self._dst_idx_pin[:k].copy_(
                torch.tensor(list(previous_rows.keys()), dtype=torch.long)
            )
            src_idx = self._src_idx_pin[:k].to(self.device, non_blocking=True)
            dst_idx = self._dst_idx_pin[:k].to(self.device, non_blocking=True)
            tokens = sampled_buf.index_select(0, src_idx).to(self.input_ids.dtype)
            self.input_ids.index_copy_(0, dst_idx, tokens)

        if active:
            self.is_padding[:active].fill_(False)
        if active < padded_rows:
            self.is_padding[active:padded_rows].fill_(True)


@dataclass
class InputBatch:
    """Lightweight per-step descriptor passed into `GPUModelRunner.execute_step()`."""

    ids: list[int]
    positions: list[int]
    owners: list[int]
    global_rows: int
    decode: bool
    sample_rows: list[int] | None = None
    previous_rows: dict[int, int] | None = None
    owner_spans: dict[int, tuple[int, int]] | None = None
    force_prefill_a2a: bool = False
