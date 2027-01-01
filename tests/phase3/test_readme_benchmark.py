"""Exercise the README scorer and stream validation without a model."""
import asyncio
import json
from decimal import Decimal

import pytest

from benchmarks.bench_readme import Example, final_number, measure


def test_final_line():
    assert final_number("Work: 32\n#### $1,234.50\n") == Decimal("1234.5")
    assert final_number("#### 1\n#### -3") == -3
    for bad in ("", "3.14", "#### 1/2", "#### 1,23", "#### 18\nmore", "x #### 7"):
        assert final_number(bad) is None


class Response:
    def __init__(self, text, finish, usage, done):
        self.events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": text}, "finish_reason": finish}]},
            {"choices": [], "usage": usage},
        ]
        self.done = done

    async def __aenter__(self):
        self.content = self.stream()
        return self

    async def __aexit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    async def stream(self):
        for event in self.events:
            yield b"data: " + json.dumps(event).encode() + b"\n"
        if self.done:
            yield b"data: [DONE]\n"


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def post(self, url, json):
        return next(self.responses)


def test_score_counts_truncation_and_unparseable_answers(tmp_path):
    usage = {"prompt_tokens": 5, "completion_tokens": 512}
    client = Client(
        Response("#### 42", "stop", dict(usage, completion_tokens=4), True),
        Response("#### 42", "length", usage, True),
        Response("It is 42", "stop", dict(usage, completion_tokens=8), True),
    )
    examples = [Example([], 5, Decimal(42))] * 3
    stats = asyncio.run(measure(client, "", examples, "gsm8k", 0, tmp_path))
    assert stats["requests"] == 3 and stats["correct"] == 1
    assert stats["truncated"] == 1 and stats["invalid_format"] == 1


@pytest.mark.parametrize("prompt,output,done", [(6, 128, True), (5, 127, True), (5, 128, False)])
def test_replay_rejects_incomplete_streams(tmp_path, prompt, output, done):
    usage = {"prompt_tokens": prompt, "completion_tokens": output}
    client = Client(Response("ok", "length", usage, done))
    with pytest.raises(RuntimeError, match="invalid stream"):
        asyncio.run(measure(client, "", [Example([], 5)], "c64", 0, tmp_path))
    assert not (tmp_path / "c64-0.json").exists()
