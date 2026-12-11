"""Independent OpenAI-compatible FastAPI + Uvicorn + ZMQ IPC frontend.

Runs in a completely separate OS process from the 8-GPU torchrun backend so
HTTP parsing, tokenization, incremental UTF-8 detokenization, and SSE framing
never share the Python GIL with the GPU engine loop.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import pickle
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
import zmq
import zmq.asyncio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer


class IncrementalDetokenizer:
    """O(1)-per-step UTF-8-safe incremental detokenizer using a sliding prefix."""

    def __init__(self, tokenizer: Tokenizer, *, skip_special_tokens: bool = True):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.token_ids: list[int] = []
        self.prefix_offset = 0
        self.read_offset = 0

    def append(self, new_ids: list[int], *, final: bool = False) -> str:
        if not new_ids and not final:
            return ""
        self.token_ids.extend(new_ids)
        total = len(self.token_ids)
        if total == self.read_offset:
            return ""

        prefix = (
            self.tokenizer.decode(
                self.token_ids[self.prefix_offset : self.read_offset],
                skip_special_tokens=self.skip_special_tokens,
            )
            if self.read_offset > self.prefix_offset
            else ""
        )
        full = self.tokenizer.decode(
            self.token_ids[self.prefix_offset : total],
            skip_special_tokens=self.skip_special_tokens,
        )
        if not final and full.endswith("\ufffd"):
            return ""

        if full.startswith(prefix):
            delta = full[len(prefix) :]
            old_read = self.read_offset
            self.read_offset = total
            if delta:
                self.prefix_offset = old_read
            return delta

        # Rare fallback if tokenizer normalization alters text across prefix_offset.
        prev_all = self.tokenizer.decode(
            self.token_ids[: self.read_offset],
            skip_special_tokens=self.skip_special_tokens,
        )
        full_all = self.tokenizer.decode(
            self.token_ids, skip_special_tokens=self.skip_special_tokens
        )
        if not final and full_all.endswith("\ufffd"):
            return ""
        old_read = self.read_offset
        self.read_offset = total
        if full_all.startswith(prev_all):
            delta = full_all[len(prev_all) :]
            if delta:
                self.prefix_offset = old_read
            return delta
        self.prefix_offset = old_read
        return full_all


class StopStringFilter:
    """Buffers the minimum tail needed to suppress stop strings during streaming."""

    def __init__(self, stop_strings: list[str], *, include_stop: bool = False):
        self.stops = [s for s in stop_strings if s]
        self.include_stop = include_stop
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.pending = ""

    def feed(self, text: str, *, final: bool = False) -> tuple[str, bool]:
        if not self.stops:
            return text, False
        self.pending += text
        earliest_pos = None
        earliest_stop = None
        for s in self.stops:
            idx = self.pending.find(s)
            if idx != -1 and (earliest_pos is None or idx < earliest_pos):
                earliest_pos = idx
                earliest_stop = s
        if earliest_pos is not None:
            end = earliest_pos + (len(earliest_stop) if self.include_stop else 0)
            emit = self.pending[:end]
            self.pending = ""
            return emit, True
        if final:
            emit = self.pending
            self.pending = ""
            return emit, False
        keep = self.max_len - 1
        if keep <= 0 or len(self.pending) <= keep:
            return "", False
        emit = self.pending[:-keep]
        self.pending = self.pending[-keep:]
        return emit, False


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


def _normalize_stop(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if s]


def _normalize_finish_reason(reason: str | None) -> str | None:
    if reason is None:
        return None
    if reason in ("stop", "length"):
        return reason
    return "stop"


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")
    include_usage: bool = False
    continuous_usage_stats: bool = False


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    prompt: str | list[int] | list[str]
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    seed: int | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    stop_token_ids: list[int] = Field(default_factory=list)
    ignore_eos: bool = False
    skip_special_tokens: bool = True
    include_stop_str_in_output: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    messages: list[dict[str, Any]]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    seed: int | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    stop_token_ids: list[int] = Field(default_factory=list)
    ignore_eos: bool = False
    skip_special_tokens: bool = True
    include_stop_str_in_output: bool = False
    chat_template_kwargs: dict[str, Any] | None = None


class ZmqFrontendState:
    """Manages ZMQ IPC sockets, tokenizer, chat encoder, and active request queues."""

    def __init__(
        self,
        model_dir: Path,
        ipc_dir: Path,
        served_model_name: str,
        *,
        default_max_model_len: int = 9216,
        default_max_tokens: int = 1024,
        default_temperature: float = 1.0,
    ):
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

        self.queues: dict[str, asyncio.Queue[tuple[list[int], str | None] | None]] = {}
        self.ctx: zmq.asyncio.Context | None = None
        self.req_sock: zmq.asyncio.Socket | None = None
        self.res_sock: zmq.asyncio.Socket | None = None
        self._recv_task: asyncio.Task | None = None

    def _check_ready_file(self) -> bool:
        if self.ready:
            return True
        ready_path = self.ipc_dir / "ready.json"
        if ready_path.exists():
            try:
                meta = json.loads(ready_path.read_text())
                self._apply_ready(meta)
                return True
            except (OSError, json.JSONDecodeError):
                return False
        return False

    def _apply_ready(self, meta: dict[str, Any]) -> None:
        self.backend_meta = meta
        if "max_model_len" in meta:
            self.max_model_len = int(meta["max_model_len"])
        if "vocab_size" in meta:
            self.vocab_size = int(meta["vocab_size"])
        self.ready = True

    async def start(self) -> None:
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

        self._check_ready_file()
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
                self._apply_ready(msg[1])
            elif kind == "events":
                for req_id, token_ids, finish_reason in msg[1]:
                    q = self.queues.get(req_id)
                    if q is not None:
                        q.put_nowait((token_ids, finish_reason))

    async def submit(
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

    def cancel_nowait(self, req_id: str) -> None:
        if self.req_sock is None:
            return
        payload = pickle.dumps(("cancel", req_id), protocol=pickle.HIGHEST_PROTOCOL)
        try:
            self.req_sock.send(payload, flags=zmq.NOBLOCK)
        except zmq.Again:
            asyncio.create_task(self.cancel(req_id))

    async def cancel(self, req_id: str) -> None:
        if self.req_sock is None:
            return
        payload = pickle.dumps(("cancel", req_id), protocol=pickle.HIGHEST_PROTOCOL)
        await self.req_sock.send(payload)

    async def send_stop(self) -> None:
        if self.req_sock is None:
            return
        payload = pickle.dumps(("stop",), protocol=pickle.HIGHEST_PROTOCOL)
        await self.req_sock.send(payload)

    def encode_prompt_text(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> list[int]:
        if self.encoding is None:
            raise HTTPException(
                status_code=500,
                detail="DeepSeek-V4 encoding_dsv4.py not found in model directory",
            )
        kwargs = chat_template_kwargs or {}
        if "thinking_mode" in kwargs:
            thinking_mode = str(kwargs["thinking_mode"])
        elif kwargs.get("thinking") is False or kwargs.get("enable_thinking") is False:
            thinking_mode = "chat"
        else:
            thinking_mode = "thinking"
        drop_thinking = bool(kwargs.get("drop_thinking", True))
        reasoning_effort = kwargs.get("reasoning_effort", None)
        norm_messages: list[dict[str, Any]] = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                parts = [
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                msg = {**msg, "content": "".join(parts)}
            norm_messages.append(msg)
        prompt_text = self.encoding.encode_messages(
            norm_messages,
            thinking_mode=thinking_mode,
            drop_thinking=drop_thinking,
            add_default_bos_token=True,
            reasoning_effort=reasoning_effort,
        )
        return self.encode_prompt_text(prompt_text)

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
        if not self._check_ready_file():
            raise HTTPException(status_code=503, detail="Backend engine is starting")
        if not token_ids:
            raise HTTPException(status_code=400, detail="Prompt must not be empty")
        if len(token_ids) >= self.max_model_len:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Prompt length ({len(token_ids)}) >= max_model_len "
                    f"({self.max_model_len})"
                ),
            )
        if any(not isinstance(t, int) or t < 0 or t >= self.vocab_size for t in token_ids):
            raise HTTPException(status_code=400, detail="Prompt token ID out of range")

        remaining = self.max_model_len - len(token_ids)
        if max_tokens is None:
            eff_max_tokens = min(self.default_max_tokens, remaining)
        else:
            if max_tokens < 1:
                raise HTTPException(status_code=400, detail="max_tokens must be >= 1")
            eff_max_tokens = min(int(max_tokens), remaining)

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
        return eff_max_tokens, sampling_kwargs


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n\n"


def create_app(state: ZmqFrontendState) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await state.start()
        try:
            yield
        finally:
            await state.stop()

    app = FastAPI(title="DeepSeek-V4 OpenAI Frontend", lifespan=lifespan)
    app.state.frontend = state

    @app.get("/health")
    async def health():
        if not state._check_ready_file():
            return JSONResponse(status_code=503, content={"status": "starting"})
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models():
        state._check_ready_file()
        return {
            "object": "list",
            "data": [
                {
                    "id": state.served_model_name,
                    "object": "model",
                    "created": state.created,
                    "owned_by": "minivllm",
                    "max_model_len": state.max_model_len,
                }
            ],
        }

    @app.post("/shutdown")
    async def shutdown():
        await state.send_stop()
        return {"status": "stopping"}

    @app.post("/tokenize")
    async def tokenize_endpoint(body: dict[str, Any]):
        state._check_ready_file()
        if "messages" in body and body["messages"] is not None:
            ids = state.encode_chat(
                body["messages"], body.get("chat_template_kwargs")
            )
        elif "prompt" in body and isinstance(body["prompt"], str):
            ids = state.encode_prompt_text(body["prompt"])
        else:
            raise HTTPException(
                status_code=400, detail="Provide either 'prompt' or 'messages'"
            )
        return {
            "count": len(ids),
            "max_model_len": state.max_model_len,
            "tokens": ids,
        }

    async def _run_generation(
        *,
        http_request: Request,
        req_id: str,
        model_name: str,
        token_ids: list[int],
        max_tokens: int,
        sampling_kwargs: dict[str, Any],
        is_chat: bool,
        stream: bool,
        include_usage: bool,
        stop_strings: list[str],
        include_stop: bool,
        skip_special_tokens: bool,
    ):
        created = int(time.time())
        prompt_tokens = len(token_ids)
        detok = IncrementalDetokenizer(
            state.tokenizer, skip_special_tokens=skip_special_tokens
        )
        stop_filter = StopStringFilter(stop_strings, include_stop=include_stop)
        queue = await state.submit(req_id, token_ids, max_tokens, sampling_kwargs)

        if not stream:
            completion_tokens = 0
            chunks: list[str] = []
            finish_reason = "stop"
            finished = False
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        finish_reason = "stop"
                        break
                    new_toks, raw_reason = item
                    completion_tokens += len(new_toks)
                    is_final = raw_reason is not None
                    delta = detok.append(new_toks, final=is_final)
                    out_text, hit_stop = stop_filter.feed(delta, final=is_final)
                    if out_text:
                        chunks.append(out_text)
                    if hit_stop:
                        finish_reason = "stop"
                        if not is_final:
                            await state.cancel(req_id)
                        finished = True
                        break
                    if is_final:
                        finish_reason = _normalize_finish_reason(raw_reason) or "stop"
                        finished = True
                        break
            except asyncio.CancelledError:
                if not finished:
                    state.cancel_nowait(req_id)
                raise
            finally:
                state.queues.pop(req_id, None)

            full_text = "".join(chunks)
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
            if is_chat:
                return {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": full_text},
                            "logprobs": None,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": usage,
                }
            return {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": full_text,
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": usage,
            }

        async def event_stream():
            completion_tokens = 0
            sent_role = False
            finished = False
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        finished = True
                        break
                    if await http_request.is_disconnected():
                        break
                    new_toks, raw_reason = item
                    completion_tokens += len(new_toks)
                    is_final = raw_reason is not None
                    delta = detok.append(new_toks, final=is_final)
                    out_text, hit_stop = stop_filter.feed(delta, final=is_final)
                    eff_reason = (
                        "stop"
                        if hit_stop
                        else (_normalize_finish_reason(raw_reason) if is_final else None)
                    )
                    if out_text or eff_reason is not None:
                        if is_chat:
                            delta_obj: dict[str, Any] = {}
                            if not sent_role:
                                delta_obj["role"] = "assistant"
                                sent_role = True
                            if out_text:
                                delta_obj["content"] = out_text
                            elif eff_reason is None:
                                delta_obj["content"] = ""
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": delta_obj,
                                        "logprobs": None,
                                        "finish_reason": eff_reason,
                                    }
                                ],
                            }
                        else:
                            chunk = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "text": out_text,
                                        "logprobs": None,
                                        "finish_reason": eff_reason,
                                    }
                                ],
                            }
                        yield _sse(chunk)

                    if hit_stop:
                        if not is_final:
                            await state.cancel(req_id)
                        finished = True
                        break
                    if is_final:
                        finished = True
                        break

                if finished and include_usage:
                    # Must be a separate chunk with choices=[] to match OpenAI
                    # and vllm bench serve's StreamedResponseHandler contract.
                    yield _sse(
                        {
                            "id": req_id,
                            "object": (
                                "chat.completion.chunk" if is_chat else "text_completion"
                            ),
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                            },
                        }
                    )
                if finished:
                    yield "data: [DONE]\n\n"
            finally:
                state.queues.pop(req_id, None)
                if not finished:
                    state.cancel_nowait(req_id)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, http_request: Request):
        prompt = req.prompt
        if isinstance(prompt, str):
            token_ids = state.encode_prompt_text(prompt)
        elif isinstance(prompt, list):
            if not prompt:
                raise HTTPException(status_code=400, detail="Empty prompt")
            if all(isinstance(x, int) for x in prompt):
                token_ids = list(prompt)
            elif len(prompt) == 1 and isinstance(prompt[0], str):
                token_ids = state.encode_prompt_text(prompt[0])
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Batched string prompts are not supported; send a single prompt",
                )
        else:
            raise HTTPException(status_code=400, detail="Unsupported prompt type")

        eff_max, sampling_kwargs = state.validate_and_prepare(
            token_ids,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            seed=req.seed,
            ignore_eos=req.ignore_eos,
            stop_token_ids=req.stop_token_ids,
        )
        req_id = f"cmpl-{uuid.uuid4().hex}"
        model_name = req.model or state.served_model_name
        include_usage = bool(req.stream_options and req.stream_options.include_usage)
        return await _run_generation(
            http_request=http_request,
            req_id=req_id,
            model_name=model_name,
            token_ids=token_ids,
            max_tokens=eff_max,
            sampling_kwargs=sampling_kwargs,
            is_chat=False,
            stream=req.stream,
            include_usage=include_usage,
            stop_strings=_normalize_stop(req.stop),
            include_stop=req.include_stop_str_in_output,
            skip_special_tokens=req.skip_special_tokens,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, http_request: Request):
        token_ids = state.encode_chat(req.messages, req.chat_template_kwargs)
        max_tokens = (
            req.max_completion_tokens
            if req.max_completion_tokens is not None
            else req.max_tokens
        )
        eff_max, sampling_kwargs = state.validate_and_prepare(
            token_ids,
            max_tokens=max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            seed=req.seed,
            ignore_eos=req.ignore_eos,
            stop_token_ids=req.stop_token_ids,
        )
        req_id = f"chatcmpl-{uuid.uuid4().hex}"
        model_name = req.model or state.served_model_name
        include_usage = bool(req.stream_options and req.stream_options.include_usage)
        return await _run_generation(
            http_request=http_request,
            req_id=req_id,
            model_name=model_name,
            token_ids=token_ids,
            max_tokens=eff_max,
            sampling_kwargs=sampling_kwargs,
            is_chat=True,
            stream=req.stream,
            include_usage=include_usage,
            stop_strings=_normalize_stop(req.stop),
            include_stop=req.include_stop_str_in_output,
            skip_special_tokens=req.skip_special_tokens,
        )

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="DeepSeek-V4 model directory")
    parser.add_argument("--ipc-dir", type=Path, required=True, help="ZMQ IPC directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="dsv4")
    parser.add_argument("--max-model-len", type=int, default=9216)
    parser.add_argument("--default-max-tokens", type=int, default=1024)
    parser.add_argument("--default-temperature", type=float, default=1.0)
    parser.add_argument("--log-level", default="warning")
    return parser


def main(args: argparse.Namespace) -> None:
    state = ZmqFrontendState(
        args.model,
        args.ipc_dir,
        args.served_model_name,
        default_max_model_len=args.max_model_len,
        default_max_tokens=args.default_max_tokens,
        default_temperature=args.default_temperature,
    )
    app = create_app(state)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        access_log=False,
    )


if __name__ == "__main__":
    main(build_parser().parse_args())
