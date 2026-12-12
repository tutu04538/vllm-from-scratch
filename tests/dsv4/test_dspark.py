"""Greedy commit boundaries and burst admission on the DSpark serving path."""
from types import SimpleNamespace

import pytest

from minivllm.engine import deepseek_v4
from minivllm.engine.dspark import greedy_prefix


@pytest.mark.parametrize(("draft", "expected"), [
    ([], [2]), ([1, 4], [2]), ([2, 4], [2, 3]), ([2, 3], [2, 3, 5]),
])
def test_verify_greedy_prefix(draft, expected):
    assert greedy_prefix([2, 3, 5], draft) == expected


def test_burst_keeps_owners_and_discards_only_unverified_suggestions(monkeypatch):
    monkeypatch.setattr(deepseek_v4.dist, "all_reduce", lambda *args, **kwargs: None)
    draft = SimpleNamespace(max_batch=1, candidates=3)
    old = SimpleNamespace(spec_token_ids=[42], num_computed_tokens=127)
    fresh = SimpleNamespace(spec_token_ids=[], num_computed_tokens=0)
    scheduler = SimpleNamespace(requests={"old": old, "new": fresh}, overlap=False, num_spec_tokens=3)
    engine = SimpleNamespace(scheduler=scheduler, new_arrivals={"new"}, runner=SimpleNamespace(),
                             configured_draft=draft, draft=draft, wants_async=True,
                             control_group=None, pending=None, pending_proposal=None,
                             _flush_proposal=lambda: None, draft_probs={}, ready_events=[])
    select = deepseek_v4.DeepseekV4Engine._select_admission_mode
    select(engine)
    assert engine.draft is None and scheduler.overlap and scheduler.num_spec_tokens == 0
    assert old.num_computed_tokens == 127 and not old.spec_token_ids
    del scheduler.requests["old"]
    select(engine)
    assert engine.draft is None
    scheduler.requests = {"next": fresh}
    engine.new_arrivals.add("next")
    select(engine)
    assert engine.draft is draft and scheduler.num_spec_tokens == 3 and not scheduler.overlap


def test_scheduler_spec_schedule_commit_and_rollback():
    from minivllm.engine.scheduler import PagePool, Request, Scheduler

    pool = PagePool(num_blocks=8, page_size=256)
    sched = Scheduler(pool, max_len=1024, max_requests=4, budget=64, reserve_history=True, asynchronous=False)
    sched.num_spec_tokens = 3
    req = Request("r0", [10, 11, 12], 3, max_tokens=16, stop_ids=frozenset({1}))
    sched.add_request(req)

    # Prefill step
    p0 = sched.schedule()
    assert p0.num_scheduled_tokens == {"r0": 3}
    assert p0.scheduled_spec_decode_tokens == {}
    toks, reason = sched.commit_tokens(req, [20], num_scheduled_spec=0)
    assert toks == [20] and reason is None
    assert req.num_tokens == 4 and req.num_computed_tokens == 3

    # Speculative decode with 3 draft tokens, 1 accepted + 1 correction => 2 committed, 2 rejected
    req.spec_token_ids = [21, 22, 23]
    p1 = sched.schedule()
    assert p1.num_scheduled_tokens == {"r0": 4}
    assert p1.scheduled_spec_decode_tokens == {"r0": [21, 22, 23]}
    assert req.num_computed_tokens == 7
    toks, reason = sched.commit_tokens(req, [21, 99], num_scheduled_spec=3)
    assert toks == [21, 99] and reason is None
    assert req.num_tokens == 6 and req.num_computed_tokens == 5

    # Stop token inside accepted prefix truncates cleanly
    req.spec_token_ids = [30, 1, 32]
    p2 = sched.schedule()
    assert p2.scheduled_spec_decode_tokens == {"r0": [30, 1, 32]}
    toks, reason = sched.commit_tokens(req, [30, 1, 32, 33], num_scheduled_spec=3)
    assert toks == [30, 1] and reason == "stop"
