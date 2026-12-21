"""Single-process Executor mirroring `vllm/v1/executor/uniproc_executor.py`."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any, Callable

from ...config.vllm import VllmConfig
from ..worker.gpu.async_utils import AsyncModelRunnerOutput
from .abstract import Executor


class UniProcExecutor(Executor):
    """In-process Executor wrapping a single `GPUWorker` (single-GPU / tests)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        worker: Any | None = None,
        *,
        local_rank: int = 0,
        distributed: bool = False,
        layer_indices: list[int] | None = None,
    ) -> None:
        self._external_worker = worker
        self._local_rank = local_rank
        self._distributed = distributed
        self._layer_indices = layer_indices
        self.worker: Any = None
        super().__init__(vllm_config)

    def _init_executor(self) -> None:
        if self._external_worker is not None:
            self.worker = self._external_worker
            return
        from ..worker.gpu.worker import GPUWorker

        self.worker = GPUWorker(
            self.vllm_config,
            local_rank=self._local_rank,
            distributed=self._distributed,
            layer_indices=self._layer_indices,
        )
        self.worker.init_device()
        self.worker.load_model()

    def collective_rpc(
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        func = getattr(self.worker, method) if isinstance(method, str) else method
        out = func(*args, **kwargs) if isinstance(method, str) else func(self.worker, *args, **kwargs)
        result = out if unique_reply_rank is not None else [out]
        if non_block:
            fut: Future = Future()
            fut.set_result(result)
            return fut
        if isinstance(result, AsyncModelRunnerOutput):
            return result.get_output()
        return result

    def shutdown(self) -> None:
        if self.worker is not None and self._external_worker is None:
            self.worker.close()
