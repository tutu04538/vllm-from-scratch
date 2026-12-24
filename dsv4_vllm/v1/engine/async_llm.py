"""Decoupled CPU AsyncLLM & ZMQ MPClient mirroring `vllm/v1/engine/async_llm.py`."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import pickle
import time
from pathlib import Path
from typing import Any

import zmq
import zmq.asyncio
from fastapi import HTTPException
from tokenizers import Tokenizer


def _load_dsv4_encoding(model_dir: Path):
    enc_path = model_dir / "encoding" / "encoding_dsv4.py"
    if not enc_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("encoding_dsv4", enc_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MPClient:
    """Async ZMQ PUSH/PULL IPC client communicating with `DPCoordinator`."""

    def __init__(self, ipc_dir: Path) -> None:
        self.ipc_dir = ipc_dir
        self.queues: dict[str, asyncio.Queue[tuple[list[int], str | None] | None]] = {}
        self.ctx: zmq.asyncio.Context | None = None
        self.req_sock: zmq.asyncio.Socket | None = None
        self.res_sock: zmq.asyncio.Socket | None = None
        self._recv_task: asyncio.Task | None = None
        self._on_ready = None

    async def start(self, on_ready=None) -> None:
        self._on_ready = on_ready
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        self.ctx = zmq.asyncio.Context()
        self.req_sock = self.ctx.socket(zmq.PUSH)
        self.req_sock.setsockopt(zmq.SNDHWM, 0)
        self.req_sock.setsockopt(zmq.LINGER, 0)
        self.req_sock.connect(f"ipc://{self.ipc_dir / 'req.ipc'}")

        self.res_sock = self.ctx.socket(zmq.PULL)
        self.res_sock.setsockopt(zmq.RCVHWM, 0)
        self.res_sock.setsockopt(zmq.LINGER, 0)
        self.res_sock.connect(f"ipc://{self.ipc_dir / 'res.ipc'}")
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def stop(self) -> None:
        if self._recv_task is not None:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
            self._recv_task = None
        for q in list(self.queues.values()):
            q.put_nowait(None)
        self.queues.clear()
        if self.req_sock is not None:
            self.req_sock.close(linger=0)
            self.req_sock = None
        if self.res_sock is not None:
            self.res_sock.close(linger=0)
            self.res_sock = None
        if self.ctx is not None:
            self.ctx.term()
            self.ctx = None

    async def _recv_loop(self) -> None:
        assert self.res_sock is not None
        while True:
            raw = await self.res_sock.recv()
            msg = pickle.loads(raw)
            kind = msg[0]
            if kind == "ready":
                if self._on_ready is not None:
                    self._on_ready(msg[1])
            elif kind == "events":
                for req_id, token_ids, finish_reason in msg[1]:
                    q = self.queues.get(req_id)
                    if q is not None:
                        q.put_nowait((token_ids, finish_reason))

    async def add_request(
        self,
        req_id: str,
        token_ids: list[int],
        max_tokens: int,
        sampling_kwargs: dict[str, Any],
    ) -> asyncio.Queue[tuple[list[int], str | None] | None]:
        assert self.req_sock is not None
        q: asyncio.Queue[tuple[list[int], str | None] | None] = asyncio.Queue()
        self.queues[req_id] = q
        payload = pickle.dumps(
            ("add", req_id, token_ids, max_tokens, sampling_kwargs),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        await self.req_sock.send(payload)
        return q

    def abort_nowait(self, req_id: str) -> None:
        """Non-cancellable abort notification safe inside `finally:` blocks."""
        if self.req_sock is None:
            return
        payload = pickle.dumps(("cancel", req_id), protocol=pickle.HIGHEST_PROTOCOL)
        try:
            self.req_sock.send(payload, flags=zmq.NOBLOCK)
        except zmq.Again:
            asyncio.create_task(self.abort(req_id))

    async def abort(self, req_id: str) -> None:
        if self.req_sock is None:
            return
        payload = pickle.dumps(("cancel", req_id), protocol=pickle.HIGHEST_PROTOCOL)
        await self.req_sock.send(payload)

    async def shutdown(self) -> None:
        if self.req_sock is None:
            return
        payload = pickle.dumps(("stop",), protocol=pickle.HIGHEST_PROTOCOL)
        await self.req_sock.send(payload)


class AsyncLLM:
    """High-level async frontend managing tokenizer, chat encoding, and MPClient."""

    def __init__(
        self,
        model_dir: Path,
        ipc_dir: Path,
        served_model_name: str,
        *,
        default_max_model_len: int = 9216,
        default_max_tokens: int = 1024,
        default_temperature: float = 1.0,
    ) -> None:
        self.model_dir = model_dir
        self.ipc_dir = ipc_dir
        self.served_model_name = served_model_name
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.created = int(time.time())

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.encoding = _load_dsv4_encoding(model_dir)
        cfg_path = model_dir / "config.json"
        hf_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        self.vocab_size = int(hf_cfg.get("vocab_size", self.tokenizer.get_vocab_size()))
        self.max_model_len = default_max_model_len
        self.backend_meta: dict[str, Any] = {}
        self.ready = False
        self.client = MPClient(ipc_dir)

    def _apply_ready(self, meta: dict[str, Any]) -> None:
        self.backend_meta = meta
        if "max_model_len" in meta:
            self.max_model_len = int(meta["max_model_len"])
        if "vocab_size" in meta:
            self.vocab_size = int(meta["vocab_size"])
        self.ready = True

    def check_ready(self) -> bool:
        if self.ready:
            return True
        ready_path = self.ipc_dir / "ready.json"
        if ready_path.exists():
            try:
                self._apply_ready(json.loads(ready_path.read_text()))
                return True
            except (OSError, json.JSONDecodeError):
                return False
        return False

    async def start(self) -> None:
        await self.client.start(on_ready=self._apply_ready)
        self.check_ready()

    async def stop(self) -> None:
        await self.client.stop()

    def encode_prompt_text(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=True).ids)

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> list[int]:
        norm_messages: list[dict[str, Any]] = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            norm_messages.append({**m, "content": content})
        kwargs = dict(chat_template_kwargs or {})
        # Match vLLM DeepseekV4Tokenizer defaults: thinking=True and
        # reasoning_effort="high" unless explicitly overridden via kwargs.
        thinking = kwargs.get("thinking")
        enable_thinking = kwargs.get("enable_thinking")
        thinking_enabled = bool(thinking) or bool(enable_thinking)
        if "thinking" not in kwargs and "enable_thinking" not in kwargs:
            thinking_enabled = True
        thinking_mode = "thinking" if thinking_enabled else "chat"

        reasoning_effort = kwargs.get("reasoning_effort")
        if not isinstance(reasoning_effort, str):
            reasoning_effort = "high" if thinking_enabled else None
        elif reasoning_effort == "none":
            thinking_mode = "chat"
            reasoning_effort = None
        elif reasoning_effort == "max":
            reasoning_effort = "max"
        elif reasoning_effort in ("low", "minimal", "medium"):
            reasoning_effort = "low"
        else:
            reasoning_effort = "high"

        if self.encoding is not None and hasattr(self.encoding, "encode_messages"):
            rendered = self.encoding.encode_messages(
                norm_messages,
                thinking_mode=thinking_mode,
                drop_thinking=bool(kwargs.get("drop_thinking", True)),
                reasoning_effort=reasoning_effort,
            )
            return list(self.tokenizer.encode(rendered, add_special_tokens=False).ids)
        # Fallback formatting if encoding_dsv4.py is absent
        parts = []
        for m in messages:
            parts.append(f"{m.get('role', 'user')}: {m.get('content', '')}")
        parts.append("assistant:")
        return self.encode_prompt_text("\n".join(parts))

    def validate_and_prepare(
        self,
        token_ids: list[int],
        *,
        max_tokens: int | None,
        temperature: float | None,
        top_p: float,
        top_k: int,
        min_p: float,
        seed: int | None,
        ignore_eos: bool,
        stop_token_ids: list[int],
    ) -> tuple[int, dict[str, Any]]:
        if not self.check_ready():
            raise HTTPException(status_code=503, detail="Backend engine is starting")
        if not token_ids:
            raise HTTPException(status_code=400, detail="Prompt must not be empty")
        if len(token_ids) >= self.max_model_len:
            raise HTTPException(
                status_code=400,
                detail=f"Prompt length ({len(token_ids)}) >= max_model_len ({self.max_model_len})",
            )
        if any(not isinstance(t, int) or t < 0 or t >= self.vocab_size for t in token_ids):
            raise HTTPException(status_code=400, detail="Prompt token ID out of range")

        remaining = self.max_model_len - len(token_ids)
        if max_tokens is None:
            eff_max = min(self.default_max_tokens, remaining)
        else:
            if max_tokens < 1:
                raise HTTPException(status_code=400, detail="max_tokens must be >= 1")
            eff_max = min(int(max_tokens), remaining)

        temp = self.default_temperature if temperature is None else float(temperature)
        if temp < 0.0:
            raise HTTPException(status_code=400, detail="temperature must be >= 0")
        if not (0.0 < float(top_p) <= 1.0):
            raise HTTPException(status_code=400, detail="top_p must be in (0, 1]")
        if int(top_k) < -1:
            raise HTTPException(status_code=400, detail="top_k must be >= -1")
        if not (0.0 <= float(min_p) <= 1.0):
            raise HTTPException(status_code=400, detail="min_p must be in [0, 1]")

        sampling_kwargs = {
            "ignore_eos": bool(ignore_eos),
            "stop_token_ids": tuple(int(t) for t in stop_token_ids),
            "temperature": temp,
            "top_k": int(top_k),
            "top_p": float(top_p),
            "min_p": float(min_p),
            "seed": None if seed is None else int(seed),
        }
        return eff_max, sampling_kwargs
