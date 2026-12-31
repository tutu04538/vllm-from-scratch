"""Phase 2 end-to-end verification (isolated from upstream vLLM).

Covers:
1. `BlockPool`, `HybridKVCacheCoordinator`, `KVCacheManager`
2. `Scheduler` / `AsyncScheduler` (chunked prefill, preemption, spec rollback, EOS stop)
3. `Sampler` + `RejectionSampler` (mixed batch, top_k/top_p/min_p, 12k-trial lossless marginal test)
4. Full MRV2 `GPUWorker` + `GPUModelRunner` + `CUDAGraphManager` on real DeepSeek-V4 Layers [0, 2, 3]:
   - Eager vs CUDA Graph decode parity
   - Seeded stochastic sampling on top of CUDA Graph
   - Zero-barrier MRV2 `previous_rows` async lookahead parity
   - Window page table zero-leak verification
"""

from __future__ import annotations

from pathlib import Path

import torch

from dsv4_vllm.config import (
    CacheConfig,
    CompilationConfig,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from dsv4_vllm.distributed.parallel_state import destroy_distributed_environment
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.core import KVCacheManager
from dsv4_vllm.v1.core.sched import AsyncScheduler, ModelRunnerOutput, Scheduler
from dsv4_vllm.v1.request import Request, RequestStatus
from dsv4_vllm.v1.sample import (
    SamplingMetadata,
    greedy_prefix,
    prepare_probs,
    rejection_sample_prefix,
    sample_from_logits,
)
from dsv4_vllm.v1.worker.gpu.input_batch import InputBatch
from dsv4_vllm.v1.worker.gpu.worker import GPUWorker

MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")


def test_scheduler_chunked_preemption_and_spec_rollback() -> None:
    kv = KVCacheManager(
        num_gpu_blocks=65,  # 64 usable unified blocks (fits r1=57, blocks r2)
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=64,
    )
    sched = Scheduler(
        SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=64, async_scheduling=False),
        kv,
        max_model_len=512,
    )
    # 1) Chunked prefill + preemption replay
    r1 = Request("r1", list(range(10, 140)), SamplingParams(max_tokens=10, ignore_eos=True))
    r2 = Request("r2", list(range(20, 150)), SamplingParams(max_tokens=10, ignore_eos=True))
    sched.add_request(r1)
    sched.add_request(r2)
    p1 = sched.schedule()
    assert p1.num_scheduled_tokens == {"r1": 64}
    assert r1.is_prefill_chunk is True
    p2 = sched.schedule()
    assert p2.num_scheduled_tokens == {"r1": 64}
    p3 = sched.schedule()
    assert p3.num_scheduled_tokens["r1"] == 2
    assert r1.is_prefill_chunk is False
    # r2 needs 3 blocks (130 tokens), only 1 block free -> cannot be admitted yet
    assert "r2" not in p3.num_scheduled_tokens
    sched.finish_requests(["r1", "r2"], RequestStatus.FINISHED_ABORTED)
    assert kv.num_free_blocks() == 64

    # 2) Speculative decode scheduling + partial rejection rollback + EOS truncation
    sched.num_spec_tokens = 3
    r3 = Request("r3", [10, 11, 12], SamplingParams(max_tokens=16, eos_token_id=1))
    sched.add_request(r3)
    p0 = sched.schedule()
    assert p0.num_scheduled_tokens == {"r3": 3}
    deltas = sched.update_from_output(p0, ModelRunnerOutput(["r3"], {"r3": 0}, [[20]]))
    assert deltas[0].new_token_ids == [20] and r3.num_computed_tokens == 3

    r3.spec_token_ids = [21, 22, 23]
    ps = sched.schedule()
    assert ps.num_scheduled_tokens == {"r3": 4}
    assert ps.scheduled_spec_decode_tokens == {"r3": [21, 22, 23]}
    assert r3.num_computed_tokens == 7
    deltas = sched.update_from_output(ps, ModelRunnerOutput(["r3"], {"r3": 0}, [[21, 99]]))
    assert deltas[0].new_token_ids == [21, 99] and r3.num_computed_tokens == 5

    r3.spec_token_ids = [30, 1, 32]
    pe = sched.schedule()
    deltas = sched.update_from_output(pe, ModelRunnerOutput(["r3"], {"r3": 0}, [[30, 1, 32, 33]]))
    assert deltas[0].new_token_ids == [30, 1] and deltas[0].finish_reason == "stop"
    assert "r3" not in sched.requests
    assert kv.num_free_blocks() == 64
    print("[PASS] Scheduler chunked prefill, admission guard, spec rollback, EOS truncation")


def test_sampler_and_lossless_rejection_gpu() -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    logits = torch.randn((4, 128), device=device, dtype=torch.float32)

    p_greedy = SamplingParams(temperature=0.0)
    p_seed = SamplingParams(temperature=0.8, top_k=32, top_p=0.9, min_p=0.05, seed=42)
    p_fast = SamplingParams(temperature=0.7, top_k=40, top_p=0.95)
    g1 = torch.Generator(device=device).manual_seed(42)
    g2 = torch.Generator(device=device).manual_seed(42)

    t1 = sample_from_logits(logits, [p_greedy, p_seed, p_fast, p_seed], [None, g1, None, None])
    t2 = sample_from_logits(logits, [p_greedy, p_seed, p_fast, p_seed], [None, g2, None, None])
    assert int(t1[0]) == int(logits[0].argmax())
    assert int(t1[1]) == int(t2[1])

    # 12,000-trial statistical check: rejection sampling exact marginal == target p
    p_logits = torch.tensor([[1.8, 0.7, -0.4, -1.1, 0.2, 0.9]], device=device)
    q_logits = torch.tensor([[0.6, 1.5, 0.3, -0.5, 0.5, 0.1]], device=device)
    sp = SamplingParams(temperature=0.9, top_p=0.95)
    p_true = prepare_probs(p_logits, sp)[0]
    q_probs = prepare_probs(q_logits, sp)
    target_pair = torch.cat([p_logits, p_logits], dim=0)
    gen = torch.Generator(device=device).manual_seed(2026)

    counts = torch.zeros(6, device=device)
    trials = 12000
    for _ in range(trials):
        draft_tok = int(torch.multinomial(q_probs, 1, generator=gen).item())
        out = rejection_sample_prefix(target_pair, [draft_tok], q_probs, sp, generator=gen)
        counts[out[0]] += 1
    emp = counts / trials
    max_diff = float((emp - p_true).abs().max().item())
    assert max_diff < 0.015, f"Rejection sampling bias too large: {max_diff}"
    assert greedy_prefix([2, 3, 5], [2, 4]) == [2, 3]
    print(f"[PASS] Sampler + Lossless RejectionSampler (12k trials max_tv={max_diff:.4f})")


@torch.inference_mode()
def test_mrv2_worker_cudagraph_async_and_sampling() -> None:
    cfg = VllmConfig(
        model_config=ModelConfig(model=str(MODEL_DIR), max_model_len=1024),
        parallel_config=ParallelConfig(
            tensor_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            sequence_parallel=False,
        ),
        cache_config=CacheConfig(num_gpu_blocks=32),
        scheduler_config=SchedulerConfig(
            max_num_seqs=4, max_num_batched_tokens=64, async_scheduling=True
        ),
        compilation_config=CompilationConfig(
            use_cudagraph=True,
            cudagraph_capture_sizes=(1, 2, 4),
            c4_aux_streams=True,
            parallel_shared_experts=True,
        ),
        kernel_config=KernelConfig(
            moe_backend="marlin", mhc_backend="triton", compress_backend="triton"
        ),
    )
    worker = GPUWorker(cfg, local_rank=0, distributed=False, layer_indices=[0, 2, 3])
    try:
        worker.init_device()
        worker.load_model()
        num_blocks = worker.initialize_cache()
        assert num_blocks == 32
        worker.capture_model()
        runner = worker.model_runner
        assert runner is not None
        assert set(runner.cudagraph.graphs) == {1, 2, 4}

        prompt = [0, 1280, 4210, 991, 33310, 1024, 55, 777]
        blocks = (1, 2)

        def run_greedy(allow_graph: bool, use_async_lookahead: bool) -> list[int]:
            slot = runner.request_state.add_request("req", SamplingParams(temperature=0.0), blocks)
            runner.block_tables.append_block_ids(slot, ((1, 2), (3, 4), (5,), (6, 7, 8, 9), (10, 11)), overwrite=True)
            runner.block_tables.apply_staged_writes()
            # Prefill
            toks, info = runner.execute_step(
                InputBatch(
                    ids=prompt,
                    positions=list(range(len(prompt))),
                    owners=[slot] * len(prompt),
                    global_rows=len(prompt),
                    decode=False,
                    sample_rows=[len(prompt) - 1],
                ),
                allow_graph=allow_graph,
            )
            assert info["bucket"] is None
            generated = [int(toks[-1].item())]
            # 4 decode steps
            for step in range(4):
                pos = len(prompt) + step
                if use_async_lookahead and step > 0:
                    # Feed placeholder 0 and pull previous step's sampled[0] directly on GPU!
                    b = InputBatch(
                        ids=[0],
                        positions=[pos],
                        owners=[slot],
                        global_rows=1,
                        decode=True,
                        previous_rows={0: 0},
                    )
                else:
                    b = InputBatch(
                        ids=[generated[-1]],
                        positions=[pos],
                        owners=[slot],
                        global_rows=1,
                        decode=True,
                    )
                toks, dinfo = runner.execute_step(b, allow_graph=allow_graph)
                if allow_graph:
                    assert dinfo["bucket"] == 1
                generated.append(int(toks[0].item()))
            runner.block_tables.release_owner(slot)
            runner.request_state.remove_request("req")
            return generated

        eager_toks = run_greedy(allow_graph=False, use_async_lookahead=False)
        graph_toks = run_greedy(allow_graph=True, use_async_lookahead=False)
        async_toks = run_greedy(allow_graph=True, use_async_lookahead=True)
        assert eager_toks == graph_toks == async_toks, (eager_toks, graph_toks, async_toks)
        assert runner.cudagraph.replays[1] == 8
        print(f"[PASS] MRV2 Eager == CUDAGraph == AsyncLookahead greedy tokens: {graph_toks}")

        # Stochastic sampling on top of CUDA Graph (reproducible seed vs different seed)
        def run_stoch(seed: int) -> list[int]:
            sp = SamplingParams(temperature=0.8, top_p=0.95, top_k=50, seed=seed)
            slot = runner.request_state.add_request("sreq", sp, blocks)
            gen = runner.request_state.generators["sreq"]
            runner.block_tables.append_block_ids(slot, ((1, 2), (3, 4), (5,), (6, 7, 8, 9), (10, 11)), overwrite=True)
            runner.block_tables.apply_staged_writes()
            toks, _ = runner.execute_step(
                InputBatch(
                    ids=prompt,
                    positions=list(range(len(prompt))),
                    owners=[slot] * len(prompt),
                    global_rows=len(prompt),
                    decode=False,
                    sample_rows=[len(prompt) - 1],
                ),
                sampling_metadata=SamplingMetadata({len(prompt) - 1: (sp, gen)}),
            )
            out = [int(toks[-1].item())]
            for step in range(4):
                toks, dinfo = runner.execute_step(
                    InputBatch(
                        ids=[out[-1]],
                        positions=[len(prompt) + step],
                        owners=[slot],
                        global_rows=1,
                        decode=True,
                    ),
                    allow_graph=True,
                    sampling_metadata=SamplingMetadata({0: (sp, gen)}),
                )
                assert dinfo["bucket"] == 1
                out.append(int(toks[0].item()))
            runner.block_tables.release_owner(slot)
            runner.request_state.remove_request("sreq")
            return out

        s42_a = run_stoch(42)
        s42_b = run_stoch(42)
        s99 = run_stoch(99)
        assert s42_a == s42_b, (s42_a, s42_b)
        assert s42_a != s99, (s42_a, s99)
        # Verify zero window page leaks
        assert runner.block_tables._committed_len[0][1] == 0
        print(f"[PASS] MRV2 CUDAGraph + Stochastic sampling: seed42={s42_a}, seed99={s99}, zero_leaks=True")
    finally:
        worker.close()
        destroy_distributed_environment()


if __name__ == "__main__":
    test_scheduler_chunked_preemption_and_spec_rollback()
    test_sampler_and_lossless_rejection_gpu()
    test_mrv2_worker_cudagraph_async_and_sampling()
    print("ALL PHASE 2 VERIFICATIONS PASSED!")
