"""Batch page-table writes on the current CUDA stream."""

import torch


def async_tensor_h2d(data, device, dtype):
    return torch.tensor(data, dtype=dtype, device="cpu", pin_memory=True).to(
        device, non_blocking=True
    )


class StagedWriteTensor:
    def __init__(self, shape, dtype, device):
        self.gpu = torch.zeros(shape, dtype=dtype, device=device)
        self.indices = []
        self.values = []

    def stage_write(self, row, start, values):
        offset = row * self.gpu.shape[1] + start
        self.indices.extend(range(offset, offset + len(values)))
        self.values.extend(values)

    def apply_write(self):
        if self.indices:
            indices = async_tensor_h2d(self.indices, self.gpu.device, torch.int64)
            values = async_tensor_h2d(self.values, self.gpu.device, self.gpu.dtype)
            self.gpu.view(-1).index_copy_(0, indices, values)
            self.values.clear()
            self.indices.clear()


class InputBuffers:
    def __init__(self, max_tokens, device):
        self.input_ids = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_tokens, dtype=torch.int64, device=device)
        self.is_padding = torch.zeros(max_tokens, dtype=torch.bool, device=device)
