"""Unit tests for fill-efficiency DeepGEMM vs SM120 W4A8 MoE kernel dispatch.

Pure-CPU tests (safe to run when GPUs are busy) verifying:
1. Exact fill-efficiency dispatch (`local_pairs / total_padded >= 0.25` & `local_pairs >= 512`)
   for deduplicated All2All inputs, including Coding Agent 1K delta prefill (`m=800..950`)
   and skewed hot-expert vs sparse uniform distributions.
2. Unfiltered AgRs fallback preserves the exact `m * k > 32 * num_experts` (`m > 1024`) rule.
3. CUDA Graph capture always stays on the static SM120 M=16 decode kernel.
4. `precomputed_total_padded == 0` short-circuits to zeros without kernel launch.
5. `FusedMoEModularKernel` forwards both `precomputed_total_padded` and `precomputed_local_pairs`
   from `PrepareResult` into `experts.apply_fp8(...)`.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from dsv4_vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from dsv4_vllm.model_executor.layers.fused_moe.experts.sm120_fp4 import (
    Sm120Mxfp4W4A8Experts,
)
from dsv4_vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEModularKernel,
)
from dsv4_vllm.model_executor.layers.fused_moe.prepare_finalize.base import (
    FusedMoEPrepareAndFinalize,
    PrepareResult,
)


def _make_experts() -> Sm120Mxfp4W4A8Experts:
    cfg = FusedMoEConfig(
        num_experts=256,
        num_local_experts=32,
        first_local_expert=0,
        top_k=8,
        hidden_dim=4096,
        intermediate_size=1536,
        swiglu_limit=7.0,
        routed_scaling_factor=2.5,
        moe_backend="sm120_fp4",
        parallel_config=FusedMoEParallelConfig(
            tp_size=4, dp_size=2, ep_size=8, ep_rank=0, use_sequence_parallel=True
        ),
    )
    return Sm120Mxfp4W4A8Experts(cfg, device=torch.device("cpu"))


def test_fill_efficiency_policy() -> None:
    exp = _make_experts()

    # 1) Coding Agent 1K delta prefill under deduplicated All2All:
    #    1,600 global tokens -> m=850 deduplicated rows, local_pairs=1,600,
    #    total_padded=4,096 (fill=39.1%) -> MUST pick DeepGEMM!
    assert exp._should_use_prefill_deepgemm(
        m=850, k=8, precomputed_total_padded=4096, precomputed_local_pairs=1600
    )

    # 2) Skewed hot-expert prefill: m=450, local_pairs=600 across 10 hot experts
    #    (total_padded=1,280, fill=46.9% >= 25%) -> MUST pick DeepGEMM!
    assert exp._should_use_prefill_deepgemm(
        m=450, k=8, precomputed_total_padded=1280, precomputed_local_pairs=600
    )

    # 3) Sparse uniform small batch: m=500, local_pairs=600 spread across 32 experts
    #    (total_padded=4,096, fill=14.6% < 25%) -> MUST stay on SM120 M=16!
    assert not exp._should_use_prefill_deepgemm(
        m=500, k=8, precomputed_total_padded=4096, precomputed_local_pairs=600
    )

    # 4) Tiny hot batch: local_pairs=200 < 512 even at high fill (78%) -> SM120 M=16!
    assert not exp._should_use_prefill_deepgemm(
        m=100, k=8, precomputed_total_padded=256, precomputed_local_pairs=200
    )

    # 5) Exact boundary: local_pairs=1024, total_padded=4096 (fill=25.0%) -> DeepGEMM!
    assert exp._should_use_prefill_deepgemm(
        m=650, k=8, precomputed_total_padded=4096, precomputed_local_pairs=1024
    )

    # 6) Zero local work -> False
    assert not exp._should_use_prefill_deepgemm(
        m=100, k=8, precomputed_total_padded=0, precomputed_local_pairs=0
    )

    # 7) CUDA Graph capture -> ALWAYS False regardless of fill
    assert not exp._should_use_prefill_deepgemm(
        m=2048,
        k=8,
        precomputed_total_padded=4096,
        precomputed_local_pairs=3500,
        is_capturing=True,
    )

    # 8) Unfiltered AgRs fallback (no precomputed metadata): preserves m > 1024
    assert not exp._should_use_prefill_deepgemm(m=1024, k=8)
    assert exp._should_use_prefill_deepgemm(m=1025, k=8)
    print("[PASS] test_fill_efficiency_policy")


def test_apply_fp8_dispatch_and_modular_forwarding() -> None:
    exp = _make_experts()
    calls: list[tuple[str, int | None]] = []

    def fake_prefill(a_q, a_sf, tw, tids, out, *, precomputed_total_padded=None):
        calls.append(("deepgemm", precomputed_total_padded))
        return out.fill_(2.0)

    def fake_decode(a_q, a_sf, tw, tids, out):
        calls.append(("sm120", None))
        return out.fill_(1.0)

    exp._apply_prefill_deepgemm = fake_prefill  # type: ignore[method-assign]
    exp._apply_decode_sm120 = fake_decode  # type: ignore[method-assign]

    a_q = torch.zeros((850, 16), dtype=torch.float8_e4m3fn)
    a_sf = torch.zeros((850, 1), dtype=torch.int32)
    tw = torch.ones((850, 8), dtype=torch.float32)
    tids = torch.zeros((850, 8), dtype=torch.int32)

    # Zero local work short-circuits without invoking either kernel
    out0 = exp.apply_fp8(a_q, a_sf, tw, tids, precomputed_total_padded=0, precomputed_local_pairs=0)
    assert out0.shape == (850, 16) and float(out0.abs().sum()) == 0.0 and not calls

    # High-fill deduplicated All2All (m=850, pairs=1600, padded=4096) -> DeepGEMM
    out1 = exp.apply_fp8(a_q, a_sf, tw, tids, precomputed_total_padded=4096, precomputed_local_pairs=1600)
    assert float(out1[0, 0]) == 2.0 and calls[-1] == ("deepgemm", 4096)

    # Low-fill deduplicated All2All (m=850, pairs=600, padded=4096) -> SM120 M=16
    out2 = exp.apply_fp8(a_q, a_sf, tw, tids, precomputed_total_padded=4096, precomputed_local_pairs=600)
    assert float(out2[0, 0]) == 1.0 and calls[-1] == ("sm120", None)

    # ModularKernel forwarding check
    class _DummyPF(FusedMoEPrepareAndFinalize):
        def prepare(self, x, topk_weights, topk_ids, *, fp8_input=None, group_ep_all_gather=False):
            return PrepareResult(
                hidden_states=None,
                fp8_input=(a_q, a_sf),
                topk_weights=tw,
                topk_ids=tids,
                out_dtype=torch.bfloat16,
                combine_ctx=None,
                precomputed_total_padded=2048,
                precomputed_local_pairs=1200,
            )

        def finalize(self, local_out, combine_ctx):
            return local_out

    import dsv4_vllm.model_executor.layers.fused_moe.modular_kernel as mk_mod
    with patch.object(mk_mod, "get_ep_group", return_value=SimpleNamespace(world_size=8)):
        mk = FusedMoEModularKernel(_DummyPF(), exp)
        out3 = mk(torch.zeros((850, 16), dtype=torch.bfloat16), tw, tids)
    assert float(out3[0, 0]) == 2.0 and calls[-1] == ("deepgemm", 2048)
    print("[PASS] test_apply_fp8_dispatch_and_modular_forwarding")


def test_ep8_flash_top6_boundary() -> None:
    exp = _make_experts()
    exp.moe_config = replace(exp.moe_config, top_k=6, intermediate_size=2048)
    use_dg = exp._should_use_prefill_deepgemm
    assert not use_dg(2048, 6)
    assert use_dg(2049, 6)
    for pairs, padded, expected in (
        (1535, 4096, False), (1536, 4096, True), (511, 1024, False),
        (512, 1024, True), (1536, 4224, False), (0, 0, False),
    ):
        kw = dict(precomputed_local_pairs=pairs, precomputed_total_padded=padded)
        assert use_dg(900, 6, **kw) == expected
        assert not use_dg(900, 6, is_capturing=True, **kw)


if __name__ == "__main__":
    test_fill_efficiency_policy()
    test_ep8_flash_top6_boundary()
    test_apply_fp8_dispatch_and_modular_forwarding()
    print("ALL FILL-EFFICIENCY MOE DISPATCH UNIT TESTS PASSED!")
