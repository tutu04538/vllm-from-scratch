from minivllm.engine.scheduler import PagePool, Request, Scheduler


def test_readmission_checks_full_history_before_allocating_a_chunk():
    pages = PagePool(5, 4)
    other = Request("other", [1] * 8, 8, 4, frozenset())
    resumed = Request("resumed", [2] * 10, 4, 16, frozenset())
    assert pages.allocate(other, 8)
    assert not pages.allocate(resumed, 4, check_history=True)
    assert "resumed" not in pages.pages and pages.num_free_blocks() == 2
    pages.release(other.request_id)
    assert pages.allocate(resumed, 4, check_history=True)
    assert len(pages.pages["resumed"]) == 1 and pages.num_free_blocks() == 3


def test_preemption_replays_history_and_recycles_pages():
    pool = PagePool(3, 2)
    scheduler = Scheduler(pool, 8, 2, 4, True, True)
    a, b = (Request(k, [1, 2], 2, 3, frozenset({9})) for k in ("a", "b"))
    for req in (a, b):
        scheduler.add_request(req)
    assert scheduler.schedule().num_scheduled_tokens == {"a": 2, "b": 2}
    for req in (a, b):
        assert req.num_output_placeholders == 1
        assert scheduler.commit_token(req, 3) is None
    plan = scheduler.schedule()
    assert plan.num_scheduled_tokens == {"a": 1} and plan.preempted_req_ids == ["b"]
    assert b.num_computed_tokens == b.num_output_placeholders == 0
    assert scheduler.commit_token(a, 9) == "stop"
    assert scheduler.remove("a")
    assert scheduler.schedule().num_scheduled_tokens == {"b": 3}
    assert scheduler.remove("b") and not scheduler.remove("b")
    assert pool.num_free_blocks() == 2 and not pool.pages
