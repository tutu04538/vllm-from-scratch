"""CPU unit tests for the decoupled OpenAI FastAPI + ZMQ IPC frontend."""

from __future__ import annotations

import json
import pickle
import threading
import time
from pathlib import Path

import pytest
import zmq
from fastapi.testclient import TestClient

from minivllm.entrypoints.dsv4_openai_frontend import (
    IncrementalDetokenizer,
    StopStringFilter,
    ZmqFrontendState,
    create_app,
)

MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")


class _MockZmqBackend:
    """In-process mock ZMQ backend speaking the exact dsv4_zmq_backend protocol."""

    def __init__(self, ipc_dir: Path, tokenizer):
        self.ipc_dir = ipc_dir
        self.tokenizer = tokenizer
        self.received_cmds: list[tuple] = []
        self.cancelled_ids: list[str] = []
        self.stop_event = threading.Event()
        self.ctx = zmq.Context()
        self.req_sock = self.ctx.socket(zmq.PULL)
        self.req_sock.bind(f"ipc://{ipc_dir / 'req.ipc'}")
        self.res_sock = self.ctx.socket(zmq.PUSH)
        self.res_sock.bind(f"ipc://{ipc_dir / 'res.ipc'}")
        self.ready_path = ipc_dir / "ready.json"
        self.ready_meta = {
            "max_model_len": 9216,
            "vocab_size": 129280,
            "eos_token_id": 1,
        }
        self.ready_path.write_text(json.dumps(self.ready_meta))
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        poller = zmq.Poller()
        poller.register(self.req_sock, zmq.POLLIN)
        while not self.stop_event.is_set():
            events = dict(poller.poll(timeout=20))
            if self.req_sock not in events:
                continue
            cmd = pickle.loads(self.req_sock.recv())
            self.received_cmds.append(cmd)
            if cmd[0] == "stop":
                break
            if cmd[0] == "cancel":
                self.cancelled_ids.append(cmd[1])
                continue
            if cmd[0] == "add":
                _, req_id, _prompt_ids, max_tokens, _sampling = cmd
                # Emit Chinese + ASCII + EOS token one by one (or multi-token chunk).
                reply_text = "你好世界! Hello, DeepSeek-V4 STOP_HERE trailing"
                ids = list(self.tokenizer.encode(reply_text, add_special_tokens=False).ids)
                ids = ids[: max(1, min(len(ids), max_tokens))]
                for i, tok in enumerate(ids):
                    is_last = i == len(ids) - 1
                    reason = "length" if (is_last and len(ids) == max_tokens) else ("stop" if is_last else None)
                    self.res_sock.send(
                        pickle.dumps(("events", [(req_id, [tok], reason)]))
                    )
                    time.sleep(0.001)

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        self.req_sock.close(linger=0)
        self.res_sock.close(linger=0)
        self.ctx.term()


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="DeepSeek-V4 model dir not present")
def test_incremental_detokenizer_utf8_and_special_tokens():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    sample = "你好，世界！🚀 DeepSeek-V4 推理优化 test 123\n第二行"
    ids = list(tok.encode(sample, add_special_tokens=False).ids)
    # Include EOS token (id=1) at the end, which should be skipped when skip_special_tokens=True
    ids_with_eos = ids + [1]

    detok = IncrementalDetokenizer(tok, skip_special_tokens=True)
    pieces = []
    for i, t in enumerate(ids_with_eos):
        delta = detok.append([t], final=(i == len(ids_with_eos) - 1))
        assert "\ufffd" not in delta
        pieces.append(delta)
    assert "".join(pieces) == sample


def test_stop_string_filter():
    flt = StopStringFilter(["STOP", "END"])
    out = []
    stopped = False
    for chunk in ["hel", "lo ", "ST", "OP", " ignored"]:
        text, hit = flt.feed(chunk)
        out.append(text)
        if hit:
            stopped = True
            break
    assert stopped
    assert "".join(out) == "hello "


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="DeepSeek-V4 model dir not present")
def test_openai_frontend_endpoints_and_sse_usage_contract(tmp_path):
    state = ZmqFrontendState(MODEL_DIR, tmp_path, "dsv4")
    backend = _MockZmqBackend(tmp_path, state.tokenizer)
    app = create_app(state)
    try:
        with TestClient(app) as client:
            r = client.get("/health")
            assert r.status_code == 200
            assert r.json()["status"] == "ok"

            r = client.get("/v1/models")
            assert r.status_code == 200
            assert r.json()["data"][0]["id"] == "dsv4"

            # 1) Non-streaming /v1/completions with string prompt & sampling params
            r = client.post(
                "/v1/completions",
                json={
                    "model": "dsv4",
                    "prompt": "Hello",
                    "max_tokens": 64,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "top_k": 50,
                    "min_p": 0.05,
                    "seed": 42,
                    "ignore_eos": True,
                    "stream": False,
                },
            )
            assert r.status_code == 200
            body = r.json()
            assert body["object"] == "text_completion"
            assert "你好世界! Hello, DeepSeek-V4" in body["choices"][0]["text"]
            assert body["usage"]["prompt_tokens"] >= 1
            assert body["usage"]["completion_tokens"] >= 1
            add_cmd = [c for c in backend.received_cmds if c[0] == "add"][-1]
            assert add_cmd[4]["temperature"] == 0.6
            assert add_cmd[4]["top_p"] == 0.95
            assert add_cmd[4]["top_k"] == 50
            assert add_cmd[4]["min_p"] == 0.05
            assert add_cmd[4]["seed"] == 42
            assert add_cmd[4]["ignore_eos"] is True

            # 2) Streaming /v1/completions with token-ID prompt & include_usage=True
            with client.stream(
                "POST",
                "/v1/completions",
                json={
                    "model": "dsv4",
                    "prompt": [0, 33310],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as resp:
                assert resp.status_code == 200
                lines = [
                    line[len("data: ") :]
                    for line in resp.iter_lines()
                    if line.startswith("data: ")
                ]
            assert lines[-1] == "[DONE]"
            chunks = [json.loads(x) for x in lines[:-1]]
            # CRITICAL vllm bench serve contract: final chunk before [DONE]
            # has choices=[] and usage={...}.
            assert chunks[-1]["choices"] == []
            assert chunks[-1]["usage"]["prompt_tokens"] == 2
            assert chunks[-1]["usage"]["completion_tokens"] > 0
            text = "".join(
                c["choices"][0]["text"] for c in chunks[:-1] if c["choices"]
            )
            assert "你好世界! Hello, DeepSeek-V4" in text

            # 3) Streaming /v1/chat/completions with stop string + thinking=False
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "dsv4",
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
                    ],
                    "max_completion_tokens": 64,
                    "temperature": 0.7,
                    "stop": ["STOP_HERE"],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"thinking": False},
                },
            ) as resp:
                assert resp.status_code == 200
                lines = [
                    line[len("data: ") :]
                    for line in resp.iter_lines()
                    if line.startswith("data: ")
                ]
            assert lines[-1] == "[DONE]"
            chunks = [json.loads(x) for x in lines[:-1]]
            assert chunks[-1]["choices"] == []
            assert chunks[-1]["usage"]["completion_tokens"] > 0
            content = "".join(
                c["choices"][0]["delta"].get("content", "")
                for c in chunks[:-1]
                if c["choices"]
            )
            assert content == "你好世界! Hello, DeepSeek-V4 "
            assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    finally:
        backend.close()
