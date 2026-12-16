"""FusedMoE layer mirroring `vllm/model_executor/layers/fused_moe/layer.py`.

Delegates cleanly to `FusedMoEModularKernel(prepare_finalize, experts)` so communication
(`SingleShotFP8AgRs` / `PrefillFP8All2All` / `StandardAgRs`) is orthogonally decoupled
from local expert GEMM kernels (`Sm120Mxfp4W4A8Experts` / `Marlin` / `DeepGEMM`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ....distributed.parallel_state import get_ep_group
from .config import FusedMoEConfig
from .modular_kernel import FusedMoEModularKernel
from .oracle import select_mxfp4_experts
from .prepare_finalize import (
    PrefillFP8All2AllPrepareFinalize,
    SingleShotFP8AgRsPrepareFinalize,
    StandardAgRsPrepareFinalize,
)


class FusedMoE(nn.Module):
    """Expert-parallel MoE wrapper composing `FusedMoEModularKernel`."""

    def __init__(self, moe_config: FusedMoEConfig, device: torch.device) -> None:
        super().__init__()
        self.moe_config = moe_config
        self.experts = select_mxfp4_experts(moe_config, device)
        self._standard_pf = StandardAgRsPrepareFinalize(moe_config)
        self._fp8_ag_pf = SingleShotFP8AgRsPrepareFinalize(moe_config)
        self._fp8_a2a_pf = PrefillFP8All2AllPrepareFinalize(moe_config)

        self._standard_kernel = FusedMoEModularKernel(self._standard_pf, self.experts)
        self._fp8_kernel = FusedMoEModularKernel(
            self._fp8_ag_pf,
            self.experts,
            prefill_prepare_finalize=self._fp8_a2a_pf,
        )

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        group_ep_all_gather: bool = False,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        enable_fp8_comm: bool = False,
        enable_prefill_a2a: bool = False,
        prefill_a2a_min_rows: int = 1536,
        force_prefill_a2a: bool = False,
    ) -> torch.Tensor:
        ep = get_ep_group()
        use_sp = self.moe_config.parallel_config.use_sequence_parallel
        has_apply_fp8 = hasattr(self.experts, "apply_fp8")
        if ep.world_size > 1 and enable_fp8_comm and has_apply_fp8 and use_sp:
            self._fp8_kernel.prefill_a2a_min_rows = prefill_a2a_min_rows
            return self._fp8_kernel(
                x,
                topk_weights,
                topk_ids,
                fp8_input=fp8_input,
                group_ep_all_gather=group_ep_all_gather,
                enable_prefill_a2a=enable_prefill_a2a,
                force_prefill_a2a=force_prefill_a2a,
            )
        return self._standard_kernel(
            x,
            topk_weights,
            topk_ids,
            fp8_input=fp8_input,
            group_ep_all_gather=group_ep_all_gather,
        )
