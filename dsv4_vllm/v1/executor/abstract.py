"""Abstract Executor interface mirroring `vllm/v1/executor/abstract.py`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import Future
from typing import Any, Callable

from ...config.vllm import VllmConfig
from ..core.sched.output import ModelRunnerOutput, SchedulerOutput


class Executor(ABC):
    """Base executor coordinating `EngineCore` -> `GPUWorker` RPCs."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        self._init_executor()

    @abstractmethod
    def _init_executor(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def collective_rpc(
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        unique_reply_rank: int | None = None,
    ) -> Any:
        raise NotImplementedError

    def determine_available_memory(self) -> list[int]:
        """Return available unified KV block counts from all workers."""
        return self.collective_rpc("determine_num_available_blocks")

    def initialize_from_config(self, num_blocks: int) -> None:
        self.collective_rpc("initialize_cache", args=(num_blocks,))
        self.collective_rpc("capture_model")

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        non_block: bool = False,
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        return self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            unique_reply_rank=0,
            non_block=non_block,
        )

    def sample_tokens(
        self,
        grammar_output: Any = None,
        non_block: bool = False,
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        return self.collective_rpc(
            "sample_tokens",
            args=(grammar_output,),
            unique_reply_rank=0,
            non_block=non_block,
        )

    def execute_dummy_batch(self, non_block: bool = False) -> Any:
        return self.collective_rpc("execute_dummy_batch", unique_reply_rank=0, non_block=non_block)

    @abstractmethod
    def shutdown(self) -> None:
        raise NotImplementedError
