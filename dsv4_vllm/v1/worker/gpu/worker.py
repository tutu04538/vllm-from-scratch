"""GPUWorker mirroring `vllm/v1/worker/gpu_worker.py`."""

from __future__ import annotations

import torch

from ....config.vllm import VllmConfig
from ....distributed.parallel_state import (
    init_distributed_environment,
    init_single_gpu_parallel,
    initialize_model_parallel,
)
from ....model_executor.models.deepseek_v4 import DeepseekV4ForCausalLM
from .memory_profiler import determine_available_kv_blocks, memory_snapshot
from .model_runner import GPUModelRunner


class GPUWorker:
    """Owns device init, model loading, KV cache sizing, and MRV2 `GPUModelRunner`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int = 0,
        *,
        distributed: bool = True,
        layer_indices: list[int] | None = None,
    ) -> None:
        self.vllm_config = vllm_config
        self.local_rank = local_rank
        self.distributed = distributed
        self.layer_indices = layer_indices
        self.device = torch.device("cuda", local_rank)
        self.initial_memory: dict[str, int] = {}
        self.model: DeepseekV4ForCausalLM | None = None
        self.model_runner: GPUModelRunner | None = None
        self.memory_ledger: dict = {}
        self.num_blocks: int = 0

    def init_device(self) -> None:
        torch.cuda.set_device(self.device)
        self.initial_memory = memory_snapshot(self.device)
        pc = self.vllm_config.parallel_config
        if self.distributed and pc.world_size > 1:
            init_distributed_environment(local_rank=self.local_rank)
            initialize_model_parallel(
                tensor_model_parallel_size=pc.tensor_parallel_size,
                data_parallel_size=pc.data_parallel_size,
                enable_expert_parallel=pc.enable_expert_parallel,
                sequence_parallel=pc.sequence_parallel,
                tp_reduce_dtype=pc.tp_reduce_dtype,
                ep_reduce_dtype=pc.ep_reduce_dtype,
            )
        else:
            init_single_gpu_parallel(
                self.local_rank,
                tp_reduce_dtype=pc.tp_reduce_dtype,
                ep_reduce_dtype=pc.ep_reduce_dtype,
            )

    def load_model(self) -> DeepseekV4ForCausalLM:
        self.model = DeepseekV4ForCausalLM(
            self.vllm_config, self.device, layer_indices=self.layer_indices
        )
        self.model.load_weights()
        return self.model

    def determine_num_available_blocks(self) -> int:
        assert self.model is not None
        cc = self.vllm_config.cache_config
        sc = self.vllm_config.scheduler_config
        num_blocks, ledger = determine_available_kv_blocks(
            self.model,
            self.initial_memory,
            utilization=cc.gpu_memory_utilization,
            budget_gib=cc.memory_budget_gib,
            prefill_token_budget=sc.max_num_batched_tokens,
            fixed_blocks=cc.num_gpu_blocks,
        )
        self.memory_ledger = ledger
        return num_blocks

    def initialize_cache(self, num_blocks: int | None = None) -> int:
        assert self.model is not None
        sc = self.vllm_config.scheduler_config
        if num_blocks is None:
            num_blocks = self.determine_num_available_blocks()
        self.num_blocks = num_blocks
        width = max(sc.max_num_batched_tokens, sc.max_num_seqs)
        self.model.allocate_kv_caches(num_blocks, max_batch_tokens=width)
        self.model_runner = GPUModelRunner(self.vllm_config, self.model, self.device)
        return num_blocks

    def capture_model(self, sizes: tuple[int, ...] | None = None) -> None:
        assert self.model_runner is not None
        self.model_runner.capture_model(sizes=sizes)

    def close(self) -> None:
        if self.model_runner is not None:
            self.model_runner.close()
