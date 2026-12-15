"""Pinned async H2D & StagedWriteTensor mirroring `vllm/v1/worker/gpu/buffer_utils.py`."""

from __future__ import annotations

import torch


def async_tensor_h2d(
    data: list[int] | tuple[int, ...], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    return torch.tensor(data, dtype=dtype, device="cpu", pin_memory=True).to(
        device, non_blocking=True
    )


class StagedWriteTensor:
    """Batches scattered CPU->GPU page-table updates into one non-blocking `index_copy_`."""

    def __init__(
        self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> None:
        self.gpu = torch.zeros(shape, dtype=dtype, device=device)
        self.indices: list[int] = []
        self.values: list[int] = []

    def stage_write(self, row: int, start: int, values: tuple[int, ...] | list[int]) -> None:
        offset = row * self.gpu.shape[1] + start
        self.indices.extend(range(offset, offset + len(values)))
        self.values.extend(values)

    def apply_write(self) -> None:
        if self.indices:
            indices = async_tensor_h2d(self.indices, self.gpu.device, torch.int64)
            values = async_tensor_h2d(self.values, self.gpu.device, self.gpu.dtype)
            self.gpu.view(-1).index_copy_(0, indices, values)
            self.indices.clear()
            self.values.clear()
