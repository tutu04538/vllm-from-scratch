"""ParallelConfig mirroring `vllm/config/parallel.py` for TP4 x DP2 x EP8 on 8x5090."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ReduceDtype = Literal["bf16", "fp32"]


@dataclass
class ParallelConfig:
    """Distributed topology and PCIe communication options."""

    tensor_parallel_size: int = 4
    data_parallel_size: int = 2
    enable_expert_parallel: bool = True
    sequence_parallel: bool = True
    tp_reduce_dtype: ReduceDtype = "bf16"
    ep_reduce_dtype: ReduceDtype = "bf16"
    # Phase 4 PCIe 8x5090 communication optimizations:
    enable_fp8_comm: bool = False
    enable_prefill_a2a: bool = False
    # Exclusive threshold on aggregate EP rows per MoE call (half for TBO).
    prefill_a2a_min_rows: int = 1024
    enable_prefill_tbo: bool = True

    def __post_init__(self) -> None:
        if self.tensor_parallel_size < 1 or self.data_parallel_size < 1:
            raise ValueError("TP and DP sizes must be >= 1")
        if self.tp_reduce_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported tp_reduce_dtype: {self.tp_reduce_dtype!r}")
        if self.ep_reduce_dtype not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported ep_reduce_dtype: {self.ep_reduce_dtype!r}")

    @property
    def world_size(self) -> int:
        return self.tensor_parallel_size * self.data_parallel_size

    @property
    def expert_parallel_size(self) -> int:
        return self.world_size if self.enable_expert_parallel else 1
