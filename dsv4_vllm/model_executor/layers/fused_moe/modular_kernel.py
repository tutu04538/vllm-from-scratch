"""FusedMoEModularKernel mirroring `vllm/model_executor/layers/fused_moe/modular_kernel.py`.

Composes an orthogonal `FusedMoEPrepareAndFinalize` communication backend with any
`FusedMoEExperts` compute backend (SM120 W4A8 V2, Marlin, or DeepGEMM).
"""

from __future__ import annotations

import torch

from ....distributed.parallel_state import get_ep_group
from .experts.base import FusedMoEExperts
from .prepare_finalize.base import FusedMoEPrepareAndFinalize


class FusedMoEModularKernel:
    """Executes `prepare -> experts -> finalize` with optional large-Prefill A2A override."""

    def __init__(
        self,
        prepare_finalize: FusedMoEPrepareAndFinalize,
        experts: FusedMoEExperts,
        *,
        prefill_prepare_finalize: FusedMoEPrepareAndFinalize | None = None,
        prefill_a2a_min_rows: int = 1536,
    ) -> None:
        self.prepare_finalize = prepare_finalize
        self.experts = experts
        self.prefill_prepare_finalize = prefill_prepare_finalize
        self.prefill_a2a_min_rows = prefill_a2a_min_rows
        self._has_apply_fp8 = hasattr(experts, "apply_fp8")

    def __call__(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        fp8_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        group_ep_all_gather: bool = False,
        enable_prefill_a2a: bool = False,
        force_prefill_a2a: bool = False,
    ) -> torch.Tensor:
        ep = get_ep_group()
        use_a2a = (
            (
                force_prefill_a2a
                or (
                    enable_prefill_a2a
                    and x.size(0) * ep.world_size > self.prefill_a2a_min_rows
                )
            )
            and self.prefill_prepare_finalize is not None
            and ep.world_size > 1
            and not torch.cuda.is_current_stream_capturing()
        )
        pf = self.prefill_prepare_finalize if use_a2a else self.prepare_finalize
        prep = pf.prepare(
            x,
            topk_weights,
            topk_ids,
            fp8_input=fp8_input,
            group_ep_all_gather=group_ep_all_gather,
        )
        n_recv = (
            prep.fp8_input[0].size(0)
            if prep.fp8_input is not None
            else (prep.hidden_states.size(0) if prep.hidden_states is not None else 0)
        )
        if n_recv == 0:
            local_out = torch.empty((0, x.size(1)), dtype=prep.out_dtype, device=x.device)
        elif self._has_apply_fp8 and prep.fp8_input is not None:
            local_out = self.experts.apply_fp8(
                prep.fp8_input[0],
                prep.fp8_input[1],
                prep.topk_weights,
                prep.topk_ids,
                out_dtype=prep.out_dtype,
                precomputed_total_padded=prep.precomputed_total_padded,
                precomputed_local_pairs=prep.precomputed_local_pairs,
            )
        else:
            assert prep.hidden_states is not None
            local_out = self.experts.apply(
                prep.hidden_states, prep.topk_weights, prep.topk_ids
            )
        return pf.finalize(local_out, prep.combine_ctx)
