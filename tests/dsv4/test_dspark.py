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
