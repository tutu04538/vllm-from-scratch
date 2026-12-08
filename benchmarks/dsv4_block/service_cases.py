"""Interleaved arrivals, cancellation, streamed IDs, EOS and page reuse."""

import json

from tokenizers import Tokenizer

from minivllm.engine.deepseek_v4 import DeepseekV4Engine


def exercise_service(args, p, runner):
    engine = DeepseekV4Engine(
        runner, args.blocks, max_requests=8, token_budget=48,
        async_scheduling=args.async_scheduling, freeze_gc=args.freeze_gc,
    )
    try:
        return _exercise_service(args, p, runner, engine)
    finally:
        engine.close()


def _exercise_service(args, p, runner, engine):
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    encoded = tokenizer.encode("The capital of France is").ids
    assert encoded == json.loads((args.oracle / "paris.json").read_text())["prompt"]
    dp = p.replica
    records = []
    streams = {}
    if dp == 0:
        engine.submit("paris", encoded, max_tokens=4)
    else:
        engine.submit(
            "long",
            json.loads((args.oracle / "long.json").read_text())["prompt"],
            max_tokens=3,
        )
    stop_prompt = tokenizer.encode(
        "<｜begin▁of▁sentence｜><｜User｜>What is the capital of France?<｜Assistant｜></think>Paris."
    ).ids
    for tick in range(32):
        if tick == 1 and dp == 0:
            engine.submit("cancel", encoded, max_tokens=16)
        if tick == 2:
            if dp == 0:
                assert engine.cancel("cancel")
            else:
                engine.submit("one", encoded, max_tokens=1)
        if tick == 4 and dp == 0:
            engine.submit("stop", encoded, max_tokens=8, stop_token_ids=[11111])
        if tick == 6 and dp == 0:
            engine.submit("eos", stop_prompt, max_tokens=6)
        events, rec = engine.step()
        for event in events:
            streams.setdefault(event["request_id"], []).extend(event["token_ids"])
        records.append(dict(tick=tick, events=events, **rec))
        if tick >= 6 and rec["done"]:
            break
    else:
        raise AssertionError("continuous scheduler did not drain")
    assert engine.kv.num_free_blocks() == args.blocks - 1
    assert all(pool.used == 0 for pool in runner.cache_tables.pools)
    if dp == 0:
        assert streams["paris"] == [11111, 16, 455, 6102] and streams["stop"] == [11111]
        original = records[0]["owners"]["paris"]
        for tick, request_id in ((4, "stop"), (6, "eos")):
            recycled = records[tick]["owners"][request_id]
            assert (recycled["row"], recycled["pages"]) == (
                original["row"],
                original["pages"],
            )
        assert len(streams["cancel"]) == 1
        assert streams["eos"] == [runner.model.config["eos_token_id"]]
        assert any(
            e["finish_reason"] == "stop"
            for r in records
            for e in r["events"]
            if e["request_id"] == "eos"
        )
        assert any(
            e["finish_reason"] == "stop"
            for r in records
            for e in r["events"]
            if e["request_id"] == "stop"
        )
    else:
        assert (
            streams["long"]
            == json.loads((args.oracle / "long.json").read_text())["tokens"][:3]
        )
        assert streams["one"] == [11111]
    return {
        "ticks": records,
        "token_ids": streams,
        "text": {k: tokenizer.decode(v) for k, v in streams.items()},
        "free_after": engine.kv.num_free_blocks(),
    }
