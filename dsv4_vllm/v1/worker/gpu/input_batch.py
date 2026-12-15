"""MRV2 per-step InputBuffers & InputBatch mirroring `vllm/v1/worker/gpu/input_batch.py`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .buffer_utils import async_tensor_h2d


class InputBuffers:
    """Static pre-allocated GPU step buffers (CUDA-Graph address-stable)."""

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
        for tensor, values in (
            (self.input_ids, ids),
            (self.positions, positions),
            (self.owners, owners),
        ):
            tensor[:padded_rows].zero_()
            if active:
                if previous_rows is None:
                    src = torch.as_tensor(values, dtype=tensor.dtype, device=self.device)
                else:
                    src = async_tensor_h2d(values, self.device, tensor.dtype)
                tensor[:active].copy_(src)

        if previous_rows:
            # Zero-barrier MRV2 async lookahead: copy previous GPU sampled token
            # directly into current step's input_ids on GPU with no CPU sync!
            src_idx = async_tensor_h2d(
                list(previous_rows.values()), self.device, torch.long
            )
            dst_idx = async_tensor_h2d(list(previous_rows.keys()), self.device, torch.long)
            tokens = sampled_buf.index_select(0, src_idx).to(self.input_ids.dtype)
            self.input_ids.index_copy_(0, dst_idx, tokens)

        self.is_padding[:padded_rows].fill_(True)
        if active:
            self.is_padding[:active].fill_(False)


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
