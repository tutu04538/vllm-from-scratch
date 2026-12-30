"""Async D2H output utilities mirroring `vllm/v1/worker/gpu/async_utils.py`."""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod

import numpy as np
import torch

from ...core.sched.output import ModelRunnerOutput


@contextlib.contextmanager
def stream(to_stream: torch.cuda.Stream, from_stream: torch.cuda.Stream):
    """Lightweight CUDA stream switch avoiding current_stream/device lookups."""
    try:
        torch.cuda.set_stream(to_stream)
        yield
    finally:
        torch.cuda.set_stream(from_stream)


class AsyncModelRunnerOutput(ABC):
    """Base handle for async GPU->CPU model outputs resolved off the hot loop."""

    @abstractmethod
    def get_output(self) -> ModelRunnerOutput:
        raise NotImplementedError


class AsyncOutput(AsyncModelRunnerOutput):
    """Non-blocking D2H copy handle for sampled/verified tokens (vLLM MRV2 mirror).

    Launches pinned async D2H copies on `copy_stream` (waiting only on `main_stream`
    via GPU event dependency, ZERO CPU sync) and records a blocking `copy_event`.
    `WorkerProc`'s background `WorkerAsyncOutputCopy` thread calls `get_output()`
    while the main worker process immediately launches step N+1 on GPU.
    """

    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampled_token_ids_gpu: torch.Tensor,  # [B, max_emit] int64/int32 on GPU
        num_sampled_tokens_gpu: torch.Tensor,  # [B] int64/int32 on GPU
        main_stream: torch.cuda.Stream,
        copy_stream: torch.cuda.Stream,
        *,
        host_sampled_buf: torch.Tensor | None = None,
        host_num_buf: torch.Tensor | None = None,
    ) -> None:
        self.model_runner_output = model_runner_output
        # Blocking CUDA event sleeps instead of busy-polling the CUDA driver lock.
        self.copy_event = torch.cuda.Event(blocking=True)
        b = int(sampled_token_ids_gpu.size(0))
        if b == 0:
            self.sampled_cpu: torch.Tensor | None = None
            self.num_cpu: torch.Tensor | None = None
            self._empty = True
            return

        self._empty = False
        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            sampled_token_ids_gpu.record_stream(copy_stream)
            num_sampled_tokens_gpu.record_stream(copy_stream)
            if host_sampled_buf is not None:
                dst_s = host_sampled_buf[:b, : sampled_token_ids_gpu.size(1)]
                dst_s.copy_(sampled_token_ids_gpu, non_blocking=True)
                self.sampled_cpu = dst_s
            else:
                self.sampled_cpu = sampled_token_ids_gpu.to("cpu", non_blocking=True)

            if host_num_buf is not None:
                dst_n = host_num_buf[:b]
                dst_n.copy_(num_sampled_tokens_gpu, non_blocking=True)
                self.num_cpu = dst_n
            else:
                self.num_cpu = num_sampled_tokens_gpu.to("cpu", non_blocking=True)

            self.copy_event.record(copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        if self._empty:
            self.model_runner_output.sampled_token_ids = []
            return self.model_runner_output
        self.copy_event.synchronize()
        assert self.sampled_cpu is not None and self.num_cpu is not None
        sampled_list: list[list[int]] = self.sampled_cpu.tolist()
        num_list: list[int] = self.num_cpu.tolist()
        for toks, n in zip(sampled_list, num_list):
            del toks[n:]
        self.model_runner_output.sampled_token_ids = sampled_list
        return self.model_runner_output


def async_copy_to_np(x: torch.Tensor) -> np.ndarray:
    return x.to("cpu", non_blocking=True).numpy()
