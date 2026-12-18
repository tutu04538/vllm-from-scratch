"""Independent OpenAI-compatible FastAPI + Uvicorn API server.

Mirrors `vllm/entrypoints/openai/api_server.py`:
- Runs in a dedicated CPU process decoupled from the 8-GPU `DPCoordinator` via
  ZMQ IPC (`AsyncLLM` / `MPClient`), eliminating GIL contention.
- Implements `/health`, `/v1/models`, `/tokenize`, `/v1/completions`,
  `/v1/chat/completions`, and `/shutdown`.
- Emits the OpenAI / `vllm bench serve` required final SSE usage chunk
  (`choices: [], usage: {...}`) when `stream_options.include_usage=True`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from dsv4_vllm.entrypoints.openai.protocol import ChatCompletionRequest, CompletionRequest
from dsv4_vllm.v1.engine.async_llm import AsyncLLM
from dsv4_vllm.v1.engine.detokenizer import IncrementalDetokenizer, StopStringFilter


def _normalize_stop(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if s]


def _normalize_finish_reason(reason: str | None) -> str | None:
    if reason is None:
        return None
    return reason if reason in ("stop", "length") else "stop"


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n\n"


def create_app(engine: AsyncLLM) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(title="dsv4_vllm OpenAI API Server", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/health")
    async def health():
        if not engine.check_ready():
            return JSONResponse(status_code=503, content={"status": "starting"})
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models():
        engine.check_ready()
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.served_model_name,
                    "object": "model",
                    "created": engine.created,
                    "owned_by": "dsv4_vllm",
                    "max_model_len": engine.max_model_len,
                }
            ],
        }

    @app.post("/shutdown")
    async def shutdown():
        await engine.client.shutdown()
        return {"status": "stopping"}

    @app.post("/tokenize")
    async def tokenize_endpoint(body: dict[str, Any]):
        engine.check_ready()
        if "messages" in body and body["messages"] is not None:
            ids = engine.encode_chat(body["messages"], body.get("chat_template_kwargs"))
        elif "prompt" in body and isinstance(body["prompt"], str):
            ids = engine.encode_prompt_text(body["prompt"])
        else:
            raise HTTPException(
                status_code=400, detail="Provide either 'prompt' or 'messages'"
            )
        return {
            "count": len(ids),
            "max_model_len": engine.max_model_len,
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
            engine.tokenizer, skip_special_tokens=skip_special_tokens
        )
        stop_filter = StopStringFilter(stop_strings, include_stop=include_stop)
        queue = await engine.client.add_request(
            req_id, token_ids, max_tokens, sampling_kwargs
        )

        if not stream:
            completion_tokens = 0
            chunks: list[str] = []
            finish_reason = "stop"
            finished = False
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        finished = True
                        break
                    new_ids, reason = item
                    completion_tokens += len(new_ids)
                    final = reason is not None
                    text = detok.append(new_ids, final=final)
                    emit, hit_stop = stop_filter.feed(text, final=final)
                    if emit:
                        chunks.append(emit)
                    if hit_stop:
                        finish_reason = "stop"
                        if not final:
                            engine.client.abort_nowait(req_id)
                        finished = True
                        break
                    if final:
                        finish_reason = _normalize_finish_reason(reason) or "stop"
                        finished = True
                        break
            finally:
                engine.client.queues.pop(req_id, None)
                if not finished:
                    engine.client.abort_nowait(req_id)

            output_text = "".join(chunks)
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
                            "message": {"role": "assistant", "content": output_text},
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
                        "text": output_text,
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
                    if await http_request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    if item is None:
                        finished = True
                        break
                    new_ids, reason = item
                    completion_tokens += len(new_ids)
                    final = reason is not None
                    text = detok.append(new_ids, final=final)
                    emit, hit_stop = stop_filter.feed(text, final=final)
                    eff_finish = (
                        "stop"
                        if hit_stop
                        else (_normalize_finish_reason(reason) if final else None)
                    )
                    if hit_stop and not final:
                        engine.client.abort_nowait(req_id)

                    if is_chat:
                        delta: dict[str, Any] = {}
                        if not sent_role:
                            delta["role"] = "assistant"
                            sent_role = True
                        if emit:
                            delta["content"] = emit
                        if delta or eff_finish is not None:
                            yield _sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": delta,
                                            "finish_reason": eff_finish,
                                        }
                                    ],
                                }
                            )
                    else:
                        # Mirror vLLM completion/serving.py: always emit an SSE chunk when new tokens
                        # were generated even if detokenized text is empty (e.g. special/U+FFFD tokens).
                        if new_ids or emit or eff_finish is not None:
                            yield _sse(
                                {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "text": emit,
                                            "logprobs": None,
                                            "finish_reason": eff_finish,
                                        }
                                    ],
                                }
                            )

                    if hit_stop or final:
                        finished = True
                        if include_usage:
                            yield _sse(
                                {
                                    "id": req_id,
                                    "object": (
                                        "chat.completion.chunk"
                                        if is_chat
                                        else "text_completion"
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
                        yield "data: [DONE]\n\n"
                        break
            finally:
                engine.client.queues.pop(req_id, None)
                if not finished:
                    engine.client.abort_nowait(req_id)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, http_request: Request):
        prompt = req.prompt
        if isinstance(prompt, str):
            token_ids = engine.encode_prompt_text(prompt)
        elif isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt):
            token_ids = list(prompt)
        elif isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
            token_ids = engine.encode_prompt_text(prompt[0])
        else:
            raise HTTPException(
                status_code=400,
                detail="Only single string or token-ID list prompts are supported",
            )

        eff_max, skw = engine.validate_and_prepare(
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
        include_usage = bool(req.stream_options and req.stream_options.include_usage)
        return await _run_generation(
            http_request=http_request,
            req_id=f"cmpl-{uuid.uuid4().hex}",
            model_name=req.model or engine.served_model_name,
            token_ids=token_ids,
            max_tokens=eff_max,
            sampling_kwargs=skw,
            is_chat=False,
            stream=req.stream,
            include_usage=include_usage,
            stop_strings=_normalize_stop(req.stop),
            include_stop=req.include_stop_str_in_output,
            skip_special_tokens=req.skip_special_tokens,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, http_request: Request):
        token_ids = engine.encode_chat(req.messages, req.chat_template_kwargs)
        req_max = (
            req.max_completion_tokens
            if req.max_completion_tokens is not None
            else req.max_tokens
        )
        eff_max, skw = engine.validate_and_prepare(
            token_ids,
            max_tokens=req_max,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            seed=req.seed,
            ignore_eos=req.ignore_eos,
            stop_token_ids=req.stop_token_ids,
        )
        include_usage = bool(req.stream_options and req.stream_options.include_usage)
        return await _run_generation(
            http_request=http_request,
            req_id=f"chatcmpl-{uuid.uuid4().hex}",
            model_name=req.model or engine.served_model_name,
            token_ids=token_ids,
            max_tokens=eff_max,
            sampling_kwargs=skw,
            is_chat=True,
            stream=req.stream,
            include_usage=include_usage,
            stop_strings=_normalize_stop(req.stop),
            include_stop=req.include_stop_str_in_output,
            skip_special_tokens=req.skip_special_tokens,
        )

    return app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="dsv4_vllm OpenAI FastAPI frontend")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--ipc-dir", type=Path, required=True)
    p.add_argument("--served-model-name", type=str, default="dsv4")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-model-len", type=int, default=9216)
    p.add_argument("--default-max-tokens", type=int, default=1024)
    p.add_argument("--default-temperature", type=float, default=1.0)
    return p


def main(args: argparse.Namespace) -> None:
    engine = AsyncLLM(
        args.model,
        args.ipc_dir,
        args.served_model_name,
        default_max_model_len=args.max_model_len,
        default_max_tokens=args.default_max_tokens,
        default_temperature=args.default_temperature,
    )
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main(build_parser().parse_args())
