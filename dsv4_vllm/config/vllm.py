"""Top-level VllmConfig container mirroring `vllm/config/vllm.py`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .cache import CacheConfig
from .compilation import CompilationConfig
from .kernel import KernelConfig
from .model import ModelConfig
from .parallel import ParallelConfig
from .scheduler import SchedulerConfig
from .speculative import SpeculativeConfig


@dataclass
class VllmConfig:
    """Unified configuration passed through EngineCore, Worker, Runner, and Model."""

    model_config: ModelConfig
    parallel_config: ParallelConfig = field(default_factory=ParallelConfig)
    cache_config: CacheConfig = field(default_factory=CacheConfig)
    scheduler_config: SchedulerConfig = field(default_factory=SchedulerConfig)
    compilation_config: CompilationConfig = field(default_factory=CompilationConfig)
    speculative_config: SpeculativeConfig = field(default_factory=SpeculativeConfig)
    kernel_config: KernelConfig = field(default_factory=KernelConfig)

    @classmethod
    def from_model_path(
        cls,
        model: str | Path,
        *,
        max_model_len: int = 9216,
        tensor_parallel_size: int = 4,
        data_parallel_size: int = 2,
        enable_expert_parallel: bool = True,
        sequence_parallel: bool = True,
        moe_backend: str = "marlin",
        mhc_backend: str = "triton",
        compress_backend: str = "triton",
        tp_reduce_dtype: str = "bf16",
        ep_reduce_dtype: str = "bf16",
        num_gpu_blocks: int | None = None,
        max_num_seqs: int = 128,
        max_num_batched_tokens: int = 2048,
    ) -> "VllmConfig":
        return cls(
            model_config=ModelConfig(model=str(model), max_model_len=max_model_len),
            parallel_config=ParallelConfig(
                tensor_parallel_size=tensor_parallel_size,
                data_parallel_size=data_parallel_size,
                enable_expert_parallel=enable_expert_parallel,
                sequence_parallel=sequence_parallel,
                tp_reduce_dtype=tp_reduce_dtype,  # type: ignore[arg-type]
                ep_reduce_dtype=ep_reduce_dtype,  # type: ignore[arg-type]
            ),
            cache_config=CacheConfig(num_gpu_blocks=num_gpu_blocks),
            scheduler_config=SchedulerConfig(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
            ),
            kernel_config=KernelConfig(
                moe_backend=moe_backend,  # type: ignore[arg-type]
                mhc_backend=mhc_backend,  # type: ignore[arg-type]
                compress_backend=compress_backend,  # type: ignore[arg-type]
            ),
        )
