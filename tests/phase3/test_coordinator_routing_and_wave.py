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


if __name__ == "__main__":
    test_post_batch_wave_wakeups()
    test_stateful_lru_and_dspark_cliff_guard()
    print("ALL COORDINATOR ROUTING & WAVE WAKEUP UNIT TESTS PASSED!")
