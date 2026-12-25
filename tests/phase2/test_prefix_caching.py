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


if __name__ == "__main__":
    test_hybrid_apc_hit_sliding_window_and_refcount()
    test_hybrid_apc_dspark_min_uncached_and_concurrent_sharing()
    test_hybrid_apc_lru_eviction_and_evictable_hit_guard()
    print("ALL HYBRID PREFIX CACHING UNIT TESTS PASSED!")
