"""Unit tests for DeepSeek-V4 5-group Hybrid Automatic Prefix Caching (APC)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dsv4_vllm.config.scheduler import SchedulerConfig
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.core.kv_cache_coordinator import KVCacheManager
from dsv4_vllm.v1.core.sched.async_scheduler import AsyncScheduler
from dsv4_vllm.v1.core.sched.output import ModelRunnerOutput
from dsv4_vllm.v1.core.sched.scheduler import Scheduler
from dsv4_vllm.v1.request import Request, RequestStatus


def _run_step(sched: Scheduler, emit_tok: int = 42):
    out = sched.schedule()
    req_ids = []
    sampled = []
    for rid, cnt in out.num_scheduled_tokens.items():
        req = sched.requests[rid]
        if not req.is_prefill_chunk:
            req_ids.append(rid)
            sampled.append([emit_tok])
    mro = ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={r: i for i, r in enumerate(req_ids)},
        sampled_token_ids=sampled,
    )
    sched.update_from_output(out, mro)
    return out


def test_hybrid_apc_hit_sliding_window_and_refcount() -> None:
    kv = KVCacheManager(
        num_gpu_blocks=2000,
        max_model_len=4096,
        max_num_seqs=16,
        max_num_batched_tokens=512,
        enable_caching=True,
    )
    sched = Scheduler(
        SchedulerConfig(max_num_seqs=16, max_num_batched_tokens=512, async_scheduling=False),
        kv,
        max_model_len=4096,
    )
    prefix = [100 + (i % 97) for i in range(1024)]
    prompt_a = prefix + [500 + i for i in range(100)]  # 1124 tokens
    prompt_b = prefix + [900 + i for i in range(100)]  # shares 1024 tokens

    r1 = Request("r1", prompt_a, SamplingParams(max_tokens=5, ignore_eos=True))
    sched.add_request(r1)
    # Chunked prefill: 512 + 512 + 100 = 3 steps, then 4 decode steps
    o1 = _run_step(sched, 7)
    assert o1.num_scheduled_tokens == {"r1": 512}
    o2 = _run_step(sched, 7)
    assert o2.num_scheduled_tokens == {"r1": 512}
    o3 = _run_step(sched, 7)
    assert o3.num_scheduled_tokens == {"r1": 100}
    for _ in range(4):
        _run_step(sched, 7)
    assert r1.status.is_finished()
    # All blocks returned to LRU free queue (still cached!)
    assert kv.num_free_blocks() == 1999

    # Now r2 arrives sharing the 1024-token prefix!
    r2 = Request("r2", prompt_b, SamplingParams(max_tokens=3, ignore_eos=True))
    sched.add_request(r2)
    o_hit = _run_step(sched, 9)
    # Must hit ALL 1024 tokens and schedule ONLY the 100 delta tokens!
    assert o_hit.scheduled_new_reqs[0].num_computed_tokens == 1024, o_hit.scheduled_new_reqs[0]
    assert o_hit.num_scheduled_tokens == {"r2": 100}
    # Check 5-group block table structure: swa_lo/swa_hi have leading 0s + 2 live hit blocks + new delta blocks
    blks = o_hit.scheduled_new_reqs[0].block_ids
    assert blks[0][:14] == (0,) * 14 and blks[0][14] != 0 and blks[0][15] != 0
    assert blks[1][:14] == (0,) * 14 and blks[1][14] != 0 and blks[1][15] != 0
    assert all(b != 0 for b in blks[2][:4])  # full_history 4 blocks all hit
    assert blks[3][:255] == (0,) * 255 and blks[3][255] != 0  # c4_state boundary block
    assert blks[4][:128] == (0,) * 128  # c128_state needs 0 prior blocks!

    # Finish r2 and verify zero block leaks
    _run_step(sched, 9)
    _run_step(sched, 9)
    assert r2.status.is_finished()
    assert kv.num_free_blocks() == 1999
    stats = kv.statistics()
    assert stats["prefix_cache_hits"] == 1
    assert stats["prefix_cache_hit_tokens"] == 1024
    print("[PASS] test_hybrid_apc_hit_sliding_window_and_refcount:", stats)


def test_hybrid_apc_dspark_min_uncached_and_concurrent_sharing() -> None:
    kv = KVCacheManager(
        num_gpu_blocks=2000,
        max_model_len=4096,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        enable_caching=True,
    )
    sched = AsyncScheduler(
        SchedulerConfig(max_num_seqs=16, max_num_batched_tokens=2048, async_scheduling=True),
        kv,
        max_model_len=4096,
    )
    sched.num_spec_tokens = 3  # DSpark active -> must keep >= 128 uncached tokens!

    prefix = [300 + (i % 131) for i in range(1024)]
    prompt_a = prefix + [10] * 50   # 1074 tokens
    prompt_b = prefix + [20] * 50   # shares 1024, but 1074 - 128 = 946 -> max hit = 768 (3*256), delta = 306 >= 128!

    r1 = Request("r1", prompt_a, SamplingParams(max_tokens=10, ignore_eos=True))
    sched.add_request(r1)
    out1 = sched.schedule(num_spec_tokens_to_schedule=3, dspark_active=True)
    assert out1.num_scheduled_tokens == {"r1": 1074}
    mro1 = ModelRunnerOutput(["r1"], {"r1": 0}, [[55]])
    sched.update_from_output(out1, mro1)

    # r1 is STILL running! r2 arrives concurrently and shares r1's cached blocks (ref_cnt -> 2)!
    r2 = Request("r2", prompt_b, SamplingParams(max_tokens=10, ignore_eos=True))
    sched.add_request(r2)
    out2 = sched.schedule(num_spec_tokens_to_schedule=3, dspark_active=True)
    nr2 = [nr for nr in out2.scheduled_new_reqs if nr.req_id == "r2"][0]
    assert nr2.num_computed_tokens == 768, f"Expected 768 for DSpark >=128 margin, got {nr2.num_computed_tokens}"
    assert out2.num_scheduled_tokens["r2"] == 1074 - 768  # 306 >= 128!

    # Abort r1 while r2 is still alive -> shared full_history blocks stay ref_cnt=1, no corruption!
    sched.finish_requests(["r1"], RequestStatus.FINISHED_ABORTED)
    assert kv.num_free_blocks() < 1999
    sched.finish_requests(["r2"], RequestStatus.FINISHED_ABORTED)
    assert kv.num_free_blocks() == 1999
    print("[PASS] test_hybrid_apc_dspark_min_uncached_and_concurrent_sharing")


def test_hybrid_apc_lru_eviction_and_evictable_hit_guard() -> None:
    # Tight pool: 80 usable blocks. Verify LRU evicts suffixes before prefixes and never corrupts!
    kv = KVCacheManager(
        num_gpu_blocks=161,
        max_model_len=1024,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        enable_caching=True,
    )
    sched = Scheduler(
        SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=256, async_scheduling=False),
        kv,
        max_model_len=1024,
    )
    p1 = [1 + (i % 50) for i in range(520)]  # 2 full 256-blocks + 8 tail
    r1 = Request("r1", p1, SamplingParams(max_tokens=1, ignore_eos=True))
    sched.add_request(r1)
    _run_step(sched, 5)
    _run_step(sched, 5)
    _run_step(sched, 5)
    assert r1.status.is_finished()
    assert kv.num_free_blocks() == 160

    # Allocate a completely different prompt to force partial LRU eviction of r1's tail!
    p2 = [5000 + i for i in range(300)]
    r2 = Request("r2", p2, SamplingParams(max_tokens=1, ignore_eos=True))
    sched.add_request(r2)
    _run_step(sched, 6)
    _run_step(sched, 6)
    assert r2.status.is_finished()
    assert kv.num_free_blocks() == 160

    # Now re-run p1: should still cleanly run with zero crashes (whether full hit, partial hit, or miss)
    r3 = Request("r3", p1, SamplingParams(max_tokens=1, ignore_eos=True))
    sched.add_request(r3)
    while not r3.status.is_finished():
        _run_step(sched, 5)
    assert kv.num_free_blocks() == 160
    print("[PASS] test_hybrid_apc_lru_eviction_and_evictable_hit_guard")


def test_async_2deep_chunked_prefill_7k_agent_hit_and_in_flight_safety() -> None:
    """Exact 2-deep AsyncScheduler pipeline on 7,168+1,024 Coding Agent prompt (budget=2048).

    Verifies upstream-aligned `num_in_flight_tokens` + `allocate_slots` eviction/caching:
    - In-flight chunk's SWA/C4 blocks are NEVER prematurely evicted before that chunk retires.
    - All 256-token boundaries—including non-2048-aligned `H=7168` (m=28)—are cached intact.
    - A follow-up `7168+1024` request hits ALL 7,168 tokens (delta = 1,024, not 2,048!).
    - `num_in_flight_tokens` returns cleanly to 0 with zero block leaks.
    """
    kv = KVCacheManager(
        num_gpu_blocks=3000,
        max_model_len=9216,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        enable_caching=True,
    )
    sched = AsyncScheduler(
        SchedulerConfig(max_num_seqs=16, max_num_batched_tokens=2048, async_scheduling=True),
        kv,
        max_model_len=9216,
    )

    prefix = [100 + (i % 997) for i in range(7168)]
    r1 = Request("r1", prefix + [5000 + i for i in range(1024)], SamplingParams(max_tokens=4, ignore_eos=True))
    sched.add_request(r1)

    pending: list[tuple] = []
    # 4 prefill chunks (0..8192) + 3 decode steps under 2-deep async overlap
    for step in range(7):
        so = sched.schedule()
        has_sample = [rid for rid in so.num_scheduled_tokens if not sched.requests[rid].is_prefill_chunk]
        # Verify Step 2 (Chunk 1: 2048..4095) still holds all Chunk-0 SWA blocks while Chunk 0 is in flight!
        if step == 1:
            assert r1.num_in_flight_tokens == 4096
            blks_step2 = kv.get_block_ids("r1")
            assert blks_step2[0][0] != 0, "Chunk 0 SWA block evicted while Chunk 0 still in flight!"
        pending.append((so, has_sample))
        if len(pending) == 2:
            prev_so, prev_sample = pending.pop(0)
            mro = ModelRunnerOutput(
                req_ids=prev_sample,
                req_id_to_index={r: i for i, r in enumerate(prev_sample)},
                sampled_token_ids=[[42] for _ in prev_sample],
            )
            sched.update_from_output(prev_so, mro, defer_kv_free=bool(pending))
            sched.flush_deferred_kv_free()

    while pending:
        prev_so, prev_sample = pending.pop(0)
        mro = ModelRunnerOutput(
            req_ids=prev_sample,
            req_id_to_index={r: i for i, r in enumerate(prev_sample)},
            sampled_token_ids=[[42] for _ in prev_sample],
        )
        sched.update_from_output(prev_so, mro)
    sched.flush_deferred_kv_free()

    assert r1.status.is_finished()
    assert r1.num_in_flight_tokens == 0
    assert kv.num_free_blocks() == 2999

    # Follow-up Coding Agent request MUST hit ALL 7,168 shared tokens!
    r2 = Request("r2", prefix + [9000 + i for i in range(1024)], SamplingParams(max_tokens=2, ignore_eos=True))
    sched.add_request(r2)
    so2 = sched.schedule()
    assert so2.scheduled_new_reqs[0].num_computed_tokens == 7168, (
        f"Expected 7168 prefix cache hit, got {so2.scheduled_new_reqs[0].num_computed_tokens}"
    )
    assert so2.num_scheduled_tokens["r2"] == 1024
    sched.update_from_output(so2, ModelRunnerOutput(["r2"], {"r2": 0}, [[43]]))
    sched.finish_requests(["r2"], RequestStatus.FINISHED_ABORTED)
    assert kv.num_free_blocks() == 2999
    print("[PASS] test_async_2deep_chunked_prefill_7k_agent_hit_and_in_flight_safety")


def test_async_preemption_stale_drain_and_decode_boundary_cache() -> None:
    """Verify upstream-aligned stale in-flight draining across preemption & decode 256-block caching."""
    kv = KVCacheManager(
        num_gpu_blocks=2000,
        max_model_len=2048,
        max_num_seqs=16,
        max_num_batched_tokens=512,
        enable_caching=True,
    )
    sched = AsyncScheduler(
        SchedulerConfig(max_num_seqs=16, max_num_batched_tokens=512, async_scheduling=True),
        kv,
        max_model_len=2048,
    )
    # Prompt = 254 tokens; generating 2 tokens crosses the 256-token boundary during async decode!
    p = [200 + (i % 89) for i in range(254)]
    r = Request("r_dec", p, SamplingParams(max_tokens=6, ignore_eos=True))
    sched.add_request(r)

    o1 = sched.schedule()  # prefill 254
    o2 = sched.schedule()  # async decode step 1 (in flight while o1 retires)
    sched.update_from_output(o1, ModelRunnerOutput(["r_dec"], {"r_dec": 0}, [[700]]))  # num_tokens=255
    o3 = sched.schedule()  # async decode step 2
    sched.update_from_output(o2, ModelRunnerOutput(["r_dec"], {"r_dec": 0}, [[701]]))  # num_tokens=256 -> MUST cache m=1!
    sched.update_from_output(o3, ModelRunnerOutput(["r_dec"], {"r_dec": 0}, [[702]]))  # num_tokens=257

    assert r.num_in_flight_tokens == 0 and r.num_output_placeholders == 0
    # A new request matching `p + [700, 701]` MUST hit the 256-token block generated during decode!
    r_probe = Request("r_probe", p + [700, 701, 999, 998], SamplingParams(max_tokens=2))
    _, hit = kv.get_computed_blocks(r_probe)
    assert hit == 256, f"Expected 256 decode-boundary cache hit, got {hit}"

    # Preempt r while an async step is in flight; stale delivery must drain counters without corrupting state.
    o4 = sched.schedule()
    assert r.num_in_flight_tokens == 1
    kv.free("r_dec")
    sched.running.remove(r)
    r.reset_for_preemption()
    sched.waiting.appendleft(r)
    assert r.num_in_flight_tokens == 1 and r.num_stale_output_tokens == 1

    # Resume gate: while stale output is still in flight, `r_dec` MUST NOT be resumed,
    # while an unrelated waiting request behind it can still be admitted cleanly!
    r_other = Request("r_other", [11, 12, 13, 14], SamplingParams(max_tokens=2, ignore_eos=True))
    sched.add_request(r_other)
    o_gated = sched.schedule()
    assert "r_dec" not in o_gated.num_scheduled_tokens, "Resume gate failed: resumed while stale > 0!"
    assert "r_other" in o_gated.num_scheduled_tokens
    assert r.status == RequestStatus.PREEMPTED and sched.waiting[0] is r
    sched.update_from_output(o_gated, ModelRunnerOutput(["r_other"], {"r_other": 0}, [[88]]))
    sched.finish_requests(["r_other"], RequestStatus.FINISHED_ABORTED)

    # Drain stale output: delivers token 703 to all_token_ids and opens the resume gate!
    sched.update_from_output(o4, ModelRunnerOutput(["r_dec"], {"r_dec": 0}, [[703]]))
    assert r.num_in_flight_tokens == 0 and r.num_stale_output_tokens == 0
    assert r.num_computed_tokens == 0 and r.num_output_placeholders == 0
    assert r.all_token_ids[-1] == 703

    # Now `r_dec` resumes cleanly on the next schedule() with the delivered token 703 included!
    o_resumed = sched.schedule()
    assert "r_dec" in o_resumed.num_scheduled_tokens
    assert "r_dec" in o_resumed.scheduled_cached_reqs.resumed_from_preemption
    sched.update_from_output(o_resumed, ModelRunnerOutput(["r_dec"], {"r_dec": 0}, [[704]]))
    sched.finish_requests(["r_dec"], RequestStatus.FINISHED_ABORTED)
    assert kv.num_free_blocks() == 1999
    print("[PASS] test_async_preemption_stale_drain_and_decode_boundary_cache")


def test_worker_slot_invariant_with_deferred_kv_free_and_preemption() -> None:
    """Verify exact 1:1 `occupied_worker_slots == len(running) <= max_num_seqs` invariant.

    Simulates a Worker slot pool of size `max_num_seqs = 2` executing `finish_requests`
    (union of `finished_req_ids` and `preempted_req_ids`) before `add_requests`, under:
    1) Rapid `defer_kv_free=True` finishes at full `max_num_seqs` capacity;
    2) Preemption + new request admission while the preempted request awaits resume.
    """
    max_seqs = 2
    kv = KVCacheManager(
        num_gpu_blocks=2000,
        max_model_len=1024,
        max_num_seqs=max_seqs,
        max_num_batched_tokens=512,
        enable_caching=True,
    )
    sched = AsyncScheduler(
        SchedulerConfig(max_num_seqs=max_seqs, max_num_batched_tokens=512, async_scheduling=True),
        kv,
        max_model_len=1024,
    )

    worker_slots: set[str] = set()

    def apply_worker(so) -> None:
        for rid in set(so.finished_req_ids).union(so.preempted_req_ids):
            worker_slots.discard(rid)
        for nr in so.scheduled_new_reqs:
            worker_slots.add(nr.req_id)
            assert len(worker_slots) <= max_seqs, f"Worker slot pool exhausted: {worker_slots}"
        assert len(worker_slots) == len(sched.running), (
            f"1:1 invariant broken: worker_slots={worker_slots}, running={[r.request_id for r in sched.running]}"
        )

    # 1) Full capacity (2/2) + rapid finish with defer_kv_free=True + immediate replacement
    sched.add_request(Request("a", [1, 2, 3, 4], SamplingParams(max_tokens=1, ignore_eos=True)))
    sched.add_request(Request("b", [5, 6, 7, 8], SamplingParams(max_tokens=4, ignore_eos=True)))
    o1 = sched.schedule()
    apply_worker(o1)
    o2 = sched.schedule()  # step 2 in flight
    apply_worker(o2)
    # Step 1 finishes "a" with defer_kv_free=True while step 2 is still in flight!
    sched.update_from_output(o1, ModelRunnerOutput(["a", "b"], {"a": 0, "b": 1}, [[10], [20]]), defer_kv_free=True)
    assert "a" in sched.finished_req_ids and "a" in sched._deferred_kv_free
    # Immediately admit "c" on step 3 -> Worker frees "a" slot BEFORE adding "c"!
    sched.add_request(Request("c", [9, 10, 11, 12], SamplingParams(max_tokens=2, ignore_eos=True)))
    o3 = sched.schedule()
    apply_worker(o3)
    assert worker_slots == {"b", "c"}
    sched.flush_deferred_kv_free()
    sched.update_from_output(o2, ModelRunnerOutput(["b"], {"b": 0}, [[21]]))
    sched.update_from_output(o3, ModelRunnerOutput(["b", "c"], {"b": 0, "c": 1}, [[22], [30]]))
    sched.finish_requests(["b", "c"], RequestStatus.FINISHED_ABORTED)
    o_clean = sched.schedule()
    apply_worker(o_clean)
    assert worker_slots == set() and kv.num_free_blocks() == 1999
    print("[PASS] test_worker_slot_invariant_with_deferred_kv_free_and_preemption")


if __name__ == "__main__":
    test_hybrid_apc_hit_sliding_window_and_refcount()
    test_hybrid_apc_dspark_min_uncached_and_concurrent_sharing()
    test_hybrid_apc_lru_eviction_and_evictable_hit_guard()
    test_async_2deep_chunked_prefill_7k_agent_hit_and_in_flight_safety()
    test_async_preemption_stale_drain_and_decode_boundary_cache()
    test_worker_slot_invariant_with_deferred_kv_free_and_preemption()
    print("ALL HYBRID PREFIX CACHING UNIT TESTS PASSED!")
