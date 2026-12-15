"""FusedMoE configuration mirroring `vllm/model_executor/layers/fused_moe/config.py`."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FusedMoEParallelConfig:
    tp_size: int
    dp_size: int
    ep_size: int
    ep_rank: int
    use_sequence_parallel: bool
    ep_reduce_dtype: str = "bf16"


@dataclass(frozen=True)
class FusedMoEConfig:
    num_experts: int
    num_local_experts: int
    first_local_expert: int
    top_k: int
    hidden_dim: int
    intermediate_size: int
    swiglu_limit: float
    routed_scaling_factor: float
    moe_backend: str
    parallel_config: FusedMoEParallelConfig
    hybrid_tokens_per_expert_threshold: float = 24.0
    marlin_5090_tuned: bool = True
