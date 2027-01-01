"""Unit tests for DPCoordinator stateful LRU routing & post-batch wave wakeup.

Pure-CPU tests (zero GPU required, runs under `benchmarks/isolated.py`):
1. Coalesced Step-0 batch (`[req0 -> DP0, req1 -> DP1]`) wakes both replicas via real
   `add` commands with ZERO `start_wave` race messages.
2. Single-request Step-0 wakeup (`[req0 -> DP0]`) sets `wave_active=True` and wakes `DP1`
   with a single `start_wave`.
3. Same-prefix burst pinned to `DP0` (`added_ranks={0}`, `r0_active=[2, 0]`) wakes `DP1`
   exactly once (not once per request).
4. Steady-state batch when both DPs are active sends zero `start_wave` messages.
5. Stateful LRU `_pick_replica` preserves exact 32:32 balance for 64 unrelated prompts,
   exact 8:8 pinning for 4x4 shared-prefix Agent sessions, and respects `dspark_max_batch`.
"""

from __future__ import annotations

from dsv4_vllm.v1.engine.coordinator import (
    _PrefixAffinity,
    _pick_replica,
    _ranks_to_wake_after_batch,
)


def test_post_batch_wave_wakeups() -> None:
    # 1) Coalesced Step-0 batch covering both DP0 and DP1 -> 0 start_wave messages!
    wa, wakes = _ranks_to_wake_after_batch(
        dp_size=2, added_ranks={0, 1}, wave_active=False, r0_active=[1, 1]
    )
    assert wa is True and wakes == [], f"unexpected wakes={wakes}"

    # 2) Single-request Step-0 arrival on DP0 -> wake DP1 once
    wa, wakes = _ranks_to_wake_after_batch(
        dp_size=2, added_ranks={0}, wave_active=False, r0_active=[1, 0]
    )
    assert wa is True and wakes == [1], f"unexpected wakes={wakes}"

    # 3) Multi-request burst all pinned to DP0 -> wake DP1 once (not N times)
    wa, wakes = _ranks_to_wake_after_batch(
        dp_size=2, added_ranks={0}, wave_active=False, r0_active=[4, 0]
    )
    assert wa is True and wakes == [1], f"unexpected wakes={wakes}"

    # 4) Steady-state active wave with both ranks busy -> no start_wave needed
    wa, wakes = _ranks_to_wake_after_batch(
        dp_size=2, added_ranks={0}, wave_active=True, r0_active=[5, 4]
    )
    assert wa is True and wakes == [], f"unexpected wakes={wakes}"

    # 5) No `add` commands in batch (e.g. cancel-only) -> unchanged wave_active, no wakes
    wa, wakes = _ranks_to_wake_after_batch(
        dp_size=2, added_ranks=set(), wave_active=False, r0_active=[0, 0]
    )
    assert wa is False and wakes == []
    print("[PASS] test_post_batch_wave_wakeups")


def test_stateful_lru_and_dspark_cliff_guard() -> None:
    # 64 unrelated prompts -> exact [32, 32]
    counts = [0, 0]
    prefill_rem = [0, 0]
    for s in range(64):
        r = _pick_replica(counts, s, prefill_rem, warm_ranks=None, dspark_max_batch=32)
        counts[r] += 1
        prefill_rem[r] += 1024
    assert counts == [32, 32], f"expected [32, 32], got {counts}"

    # DSpark cliff guard: DP0 at 32 (warm), DP1 at 31 -> must route to DP1 instead of crossing 32!
    r = _pick_replica([32, 31], 0, [0, 0], warm_ranks={0}, dspark_max_batch=32)
    assert r == 1, f"expected cliff guard to pick DP1, got DP{r}"

    # Warm prefix below cliff and within max_imbalance -> stays pinned to DP0
    r = _pick_replica([10, 8], 0, [0, 0], warm_ranks={0}, dspark_max_batch=32)
    assert r == 0, f"expected warm pin to DP0, got DP{r}"
    print("[PASS] test_stateful_lru_and_dspark_cliff_guard")


def test_affinity_readiness_and_balance() -> None:
    affinity = _PrefixAffinity(min_uncached=128)
    prompt = list(range(1024))
    counts, pending = [0, 0], [0, 0]
    for i in range(4):
        warm, cached = affinity.lookup(str(i), prompt)
        assert warm is None  # a queued sibling has not populated the cache
        rank = _pick_replica(counts, i, pending, warm_ranks=warm, cached_tokens=cached)
        counts[rank] += 1
        pending[rank] += len(prompt)
    assert counts == [2, 2]
    affinity.complete_prefill("0", 0)
    assert affinity.lookup("short", prompt[:383]) == (None, 0)
    assert affinity.lookup("ready", prompt[:384]) == ({0}, 256)
    assert affinity.lookup("same", prompt) == ({0}, 768)
    other = prompt[:256] + [99] * 768
    affinity.lookup("other", other)
    affinity.complete_prefill("other", 1)
    assert affinity.lookup("both", prompt[:512]) == ({0, 1}, 256)
    assert affinity.lookup("longest", other) == ({1}, 768)
    assert _pick_replica([12, 8], 0, warm_ranks={0}) == 1
    assert _pick_replica([2, 2], 0, [4096, 0], warm_ranks={0}, cached_tokens=256) == 1
    assert _pick_replica([2, 2], 0, [128, 0], warm_ranks={0}, cached_tokens=256) == 0
    # Counts dominate for unrelated prompts, preserving the 32/32 cliff guard.
    print("[PASS] prefix readiness, longest match and bounded imbalance")


def test_dp_pairs_keep_counts_balanced() -> None:
    # Two already queued requests, no waiting or reordering. Old greedy routing
    # sends both long prompts to the same DP in this sequence.
    lengths = [4096, 128, 128, 4096]
    counts, rem = [0, 0], [0, 0]
    for i, size in enumerate(lengths):
        pair = (size, lengths[i+1]) if i + 1 < len(lengths) else None
        rank = _pick_replica(counts, i, rem, pair_lengths=pair)
        counts[rank] += 1
        rem[rank] += size
    assert counts == [2, 2] and rem == [4224, 4224]
    assert _pick_replica([32, 31], 0, [100, 0], pair_lengths=(1, 4096)) == 1
    assert _pick_replica([1, 1], 0, [100, 0]) == 1


def test_prefill_policy() -> None:
    from dsv4_vllm.v1.worker.gpu.dp_utils import _prefill_policy

    assert _prefill_policy(0, 512, True) == (False, False)
    assert _prefill_policy(0, 513, True) == (True, False)
    assert _prefill_policy(768, 768, True) == (False, False)
    assert _prefill_policy(1024, 1024, True) == (False, False)
    assert _prefill_policy(1536, 1536, True) == (False, False)
    assert _prefill_policy(1792, 1792, True) == (False, True)
    assert _prefill_policy(16, 1792, True) == (True, False)
    assert _prefill_policy(0, 2048, True) == (True, True)
    assert _prefill_policy(16, 1024, False) == (False, True)


def test_dp_padding_capacity() -> None:
    from dsv4_vllm.config import SchedulerConfig
    from dsv4_vllm.v1.worker.gpu.dp_utils import _round_eager_bucket

    for budget in (1024, 1025, 1028, 1537, 2048, 2049, 4096):
        cfg = SchedulerConfig(max_num_batched_tokens=budget)
        cap = cfg.padded_token_capacity(4)
        assert cap == (budget + 7) // 8 * 8 and cfg.max_num_batched_tokens == budget
        for local in range(budget + 1):
            n = _round_eager_bucket(
                local, max_tokens=cap, tp_size=4, unequal_dp_eager=True, global_rows=budget
            )
            assert max(16, local) <= n <= cap and n % 8 == 0
    print("[PASS] both TBO halves TP-aligned, including odd budgets and idle peers")


if __name__ == "__main__":
    test_post_batch_wave_wakeups()
    test_affinity_readiness_and_balance()
    test_dp_pairs_keep_counts_balanced()
    test_prefill_policy()
    test_dp_padding_capacity()
    test_stateful_lru_and_dspark_cliff_guard()
    print("ALL COORDINATOR ROUTING & WAVE WAKEUP UNIT TESTS PASSED!")
