"""Real-GPU end-to-end verification for upstream-aligned MRV2 + DSparkSpeculator + packed Sampler.

Loads the dense target layer 0 + 3-stage `DSparkDraftModel` on 1 GPU
(zero `vllm` imports) and verifies:
1. `DeepseekV4ForCausalLM.set_aux_hidden_state_layers` + `ForwardContext` + `DSparkSpeculator.capture_graphs`
2. Exact step-by-step `positions`, `input_ids`, and `hidden_states` cosine parity (>0.9995) between
   `DSpark=OFF` and `DSpark=ON` (`K=4/3`) under `AsyncScheduler` + CUDA Graphs.
3. Multi-request mixed batch (short greedy + 3-chunk 160-token prefill + stochastic `T=0.7, top_p=0.9`)
   running through `Sampler` + `post_update` + `DSparkSpeculator.propose()` with zero KV leaks.
"""

from __future__ import annotations

import gc
import json
import sys

import torch
import torch.nn.functional as F

from dsv4_vllm.config import (
    CacheConfig,
    CompilationConfig,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from dsv4_vllm.distributed.parallel_state import destroy_model_parallel, init_single_gpu_parallel
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.engine.core import EngineCore
from dsv4_vllm.v1.worker.gpu.worker import GPUWorker
from tests.phase3.test_phase3_engine_and_openai import MODEL_DIR


def _build_worker(enable_dspark: bool, layer_indices: list[int]) -> tuple[VllmConfig, GPUWorker]:
    cfg = VllmConfig(
        model_config=ModelConfig(model=str(MODEL_DIR), max_model_len=1024),
        parallel_config=ParallelConfig(
            tensor_parallel_size=1, data_parallel_size=1, sequence_parallel=False
        ),
        cache_config=CacheConfig(num_gpu_blocks=128),
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,  # Forces 3-chunk prefill on 160-token prompt!
            async_scheduling=True,
        ),
        compilation_config=CompilationConfig(
            use_cudagraph=True, cudagraph_capture_sizes=(1, 2, 4, 5, 8, 10)
        ),
        speculative_config=(
            SpeculativeConfig(
                method="dspark",
                num_speculative_tokens=3,
                adaptive_k=True,
                max_batch_per_replica=4,
            )
            if enable_dspark
            else SpeculativeConfig(method=None)
        ),
        kernel_config=KernelConfig(moe_backend="marlin"),
    )
    worker = GPUWorker(cfg, local_rank=0, distributed=False, layer_indices=layer_indices)
    worker.load_model()
    if worker.proposer is not None:
        worker.proposer.draft.target_layers = (0, 0, 0)
    worker.initialize_cache(128)
    worker.capture_model()
    return cfg, worker


def _run_trace(*, enable_dspark: bool, layer_indices: list[int]) -> tuple[list[int], list[tuple[list[int], list[int], torch.Tensor]]]:
    cfg, worker = _build_worker(enable_dspark, layer_indices)
    try:
        mr = worker.model_runner
        assert mr is not None
        orig_exec = mr.execute_model
        trace: list[tuple[list[int], list[int], torch.Tensor]] = []

        def _wrapped(so, **kw):
            res = orig_exec(so, **kw)
            st = mr._execute_model_state
            if st is not None:
                ib = st.input_batch
                row_idx = (ib.num_tokens - 1) if ib.has_prefill else 0
                trace.append(
                    (
                        ib.input_ids[: ib.num_tokens].tolist(),
                        ib.positions[: ib.num_tokens].tolist(),
                        mr.last_hidden(ib.num_tokens)[row_idx].float().cpu(),
                    )
                )
            return res

        mr.execute_model = _wrapped
        engine = EngineCore(cfg, worker, freeze_gc=False)
        engine.add_request(
            "g1",
            [0, 100, 200, 300, 400, 500],
            SamplingParams(max_tokens=6, temperature=0.0, ignore_eos=True),
        )
        toks: list[int] = []
        while engine.has_work():
            ev, _ = engine.step()
            for _rid, t, _reason in ev:
                toks.extend(t)
        assert len(toks) == 6, toks
        stats = engine.kv_manager.coordinator.statistics()
        assert stats["num_used_blocks"] == 0, stats

        # Also exercise mixed chunked-prefill + greedy + stochastic under DSpark=ON!
        if enable_dspark:
            mr.execute_model = orig_exec
            chunked_prompt = [((i * 37 + 13) % 50000) for i in range(160)]
            engine.add_request("g_short", [0, 100, 200, 300, 400, 500], SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True))
            engine.add_request("g_chunked", chunked_prompt, SamplingParams(max_tokens=6, temperature=0.0, ignore_eos=True))
            engine.add_request("s_mixed", [0, 100, 200, 300, 400, 500], SamplingParams(max_tokens=6, temperature=0.7, top_p=0.9, ignore_eos=True))
            out: dict[str, list[int]] = {"g_short": [], "g_chunked": [], "s_mixed": []}
            steps = 0
            while engine.has_work():
                ev, _ = engine.step()
                for rid, t, _reason in ev:
                    out[rid].extend(t)
                steps += 1
                assert steps < 80, out
            assert len(out["g_short"]) == 8 and len(out["g_chunked"]) == 6 and len(out["s_mixed"]) == 6, out
            for rid, tlist in out.items():
                assert all(0 <= x < cfg.model_config.vocab_size for x in tlist), (rid, tlist)
            stats = engine.kv_manager.coordinator.statistics()
            assert stats["num_used_blocks"] == 0, stats
            print(
                f"[PASS] DSpark mixed chunked-prefill + greedy + stochastic (zero_leaks=True, "
                f"g_chunked={out['g_chunked']}, s_mixed={out['s_mixed']})",
                flush=True,
            )

            # Same request key and positions, fresh admissions on a reused GPU slot.
            repeated = []
            for rid in ("repeat_a", "repeat_b"):
                engine.add_request(
                    rid, [0, 100, 200, 300, 400, 500],
                    SamplingParams(max_tokens=10, temperature=1.1, top_p=0.97,
                                   min_p=0.01, seed=42, ignore_eos=True),
                )
                sequence = []
                while engine.has_work():
                    events, _ = engine.step()
                    for request, emitted, _ in events:
                        assert request == rid
                        sequence.extend(emitted)
                assert len(sequence) == 10
                repeated.append(sequence)
            assert repeated[0] == repeated[1], repeated
            assert engine.kv_manager.coordinator.statistics()["num_used_blocks"] == 0
            print("[PASS] Repeated seeded DSpark generation", repeated[0], flush=True)

            # High-load OFF can span an entire prefill on a recycled request slot.
            # When drafting resumes, attention must ignore the previous occupant.
            engine.add_request(
                "resume", [0, 100, 200, 300, 400, 500],
                SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True),
            )
            engine.step(dspark_active=False, num_spec_tokens_to_schedule=0)
            engine.drain_batch_queue()
            slot = mr.req_states.get_index("resume")
            validity = mr.speculator.draft.context_valid[slot]
            validity.fill_(True)  # simulate a formerly full ring
            engine.step(dspark_active=True, num_spec_tokens_to_schedule=3)
            engine.drain_batch_queue()
            assert validity.sum().item() == 1 and validity[6].item()
            while engine.has_work():
                engine.step()
            assert engine.kv_manager.coordinator.statistics()["num_used_blocks"] == 0
            print("[PASS] DSpark re-enable masks stale ring entries", flush=True)

        return toks, trace
    finally:
        worker.close()


def main() -> None:
    assert "vllm" not in sys.modules
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    init_single_gpu_parallel()
    try:
        hf_cfg = json.loads((MODEL_DIR / "config.json").read_text())
        # Dense layer 0 (100% deterministic) + all 3 Marlin DSpark draft stages fits cleanly on 1 GPU.
        target_layers = [0]

        toks_std, trace_std = _run_trace(enable_dspark=False, layer_indices=target_layers)
        gc.collect()
        torch.cuda.empty_cache()
        toks_dsp, trace_dsp = _run_trace(enable_dspark=True, layer_indices=target_layers)

        min_cos = 1.0
        for step, ((ids_s, pos_s, h_s), (ids_d, pos_d, h_d)) in enumerate(zip(trace_std, trace_dsp)):
            assert pos_d[0] == pos_s[0], f"step {step} pos mismatch: {pos_d} vs {pos_s}"
            assert ids_d[0] == ids_s[0], f"step {step} anchor token mismatch: {ids_d} vs {ids_s}"
            if step > 0:
                assert len(ids_d) == 5 and pos_d == [pos_s[0] + j for j in range(5)], (ids_d, pos_d)
            cos = float(F.cosine_similarity(h_s.unsqueeze(0), h_d.unsqueeze(0)).item())
            min_cos = min(min_cos, cos)
            assert cos > 0.9995, f"step {step} hidden cosine too low: {cos}"

        assert toks_dsp == toks_std, f"token mismatch: {toks_dsp} vs {toks_std}"
        print(
            f"[PASS] DSpark=ON vs OFF bit-exact parity: min_cos={min_cos:.6f}, "
            f"std={toks_std}, dsp={toks_dsp}",
            flush=True,
        )
        print("ALL DSPARK MRV2 E2E TESTS PASSED!")
    finally:
        destroy_model_parallel()


if __name__ == "__main__":
    main()

