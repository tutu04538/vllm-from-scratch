"""Phase 3 end-to-end verification: EngineCore, DSparkProposer, Detokenizer, OpenAI API + ZMQ IPC.

Run under `benchmarks/isolated.py` to enforce zero runtime `vllm` imports:
    PYTHONPATH=. CUDA_VISIBLE_DEVICES=4 python3 benchmarks/isolated.py tests/phase3/test_phase3_engine_and_openai.py
"""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import sys
import tempfile
import threading
from pathlib import Path

import torch
import zmq
from fastapi.testclient import TestClient
from tokenizers import Tokenizer

from dsv4_vllm.config.cache import CacheConfig
from dsv4_vllm.config.compilation import CompilationConfig
from dsv4_vllm.config.kernel import KernelConfig
from dsv4_vllm.config.model import ModelConfig
from dsv4_vllm.config.parallel import ParallelConfig
from dsv4_vllm.config.scheduler import SchedulerConfig
from dsv4_vllm.config.speculative import SpeculativeConfig
from dsv4_vllm.config.vllm import VllmConfig
from dsv4_vllm.distributed.parallel_state import (
    destroy_model_parallel,
    init_single_gpu_parallel,
)
from dsv4_vllm.entrypoints.openai.api_server import create_app
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.engine.async_llm import AsyncLLM
from dsv4_vllm.v1.engine.coordinator import ZmqEndpoint
from dsv4_vllm.v1.engine.core import EngineCore
from dsv4_vllm.v1.engine.detokenizer import IncrementalDetokenizer, StopStringFilter
from dsv4_vllm.v1.spec_decode.dspark_proposer import DSparkProposer
from dsv4_vllm.v1.worker.gpu.worker import GPUWorker

MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")


def test_detokenizer_and_stop_filter() -> None:
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    sample_text = "你好世界! DeepSeek-V4 🚀 reasoning test."
    ids = tok.encode(sample_text, add_special_tokens=False).ids
    detok = IncrementalDetokenizer(tok)
    pieces = []
    for i, tid in enumerate(ids):
        chunk = detok.append([tid], final=(i == len(ids) - 1))
        assert "\ufffd" not in chunk, f"Unexpected U+FFFD in chunk: {chunk!r}"
        pieces.append(chunk)
    assert "".join(pieces) == sample_text

    # Stop string spanning multiple streamed chunks
    sf = StopStringFilter(["<END>", "STOP"], include_stop=False)
    out = []
    hit = False
    for c in ["Hello ", "wor", "ld<E", "ND>trailing"]:
        emit, h = sf.feed(c)
        out.append(emit)
        if h:
            hit = True
            break
    assert hit is True
    assert "".join(out) == "Hello world"

    sf2 = StopStringFilter(["STOP"], include_stop=True)
    e1, h1 = sf2.feed("abcST")
    e2, h2 = sf2.feed("OPdef")
    assert not h1 and h2
    assert e1 + e2 == "abcSTOP"
    print("[PASS] IncrementalDetokenizer (UTF-8/emoji) & StopStringFilter")


def test_adaptive_k_policy() -> None:
    class _DummyDraft:
        width = 4
        candidates = 3
        max_batch = 16

    p_fixed = DSparkProposer(_DummyDraft(), SpeculativeConfig(method="dspark", num_speculative_tokens=3, adaptive_k=False))
    assert p_fixed.select_num_candidates(1) == 3
    assert p_fixed.select_num_candidates(8) == 3

    p_adapt = DSparkProposer(_DummyDraft(), SpeculativeConfig(method="dspark", num_speculative_tokens=3, adaptive_k=True))
    assert p_adapt.select_num_candidates(1) == 4
    assert p_adapt.select_num_candidates(2) == 4
    from dsv4_vllm.config.speculative import select_dspark_k
    from dsv4_vllm.config.compilation import decode_capture_sizes

    for b, k in [(3, 4), (16, 4), (25, 4), (26, 3), (32, 3), (33, 2),
                 (42, 2), (43, 1), (64, 1)]:
        assert p_adapt.select_num_candidates(b) == k
        assert b * (k + 1) <= 128
        assert p_fixed.select_num_candidates(b) == 3
    assert decode_capture_sizes((1, 4, 8), 16, 32, 4, 4) == (1, 4, 5, 8, 10)
    assert select_dspark_k(8, 4, True, 32) == 3
    assert select_dspark_k(4, 4, True, 0) == 3
    assert select_dspark_k(4, 0, True, 128) == 0
    print("[PASS] DSpark verification row budget and fixed K")


def test_engine_core_and_openai_zmq_gpu() -> None:
    assert "vllm" not in sys.modules
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    init_single_gpu_parallel()
    try:
        cfg = VllmConfig(
            model_config=ModelConfig(model=str(MODEL_DIR), max_model_len=1024),
            parallel_config=ParallelConfig(
                tensor_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
                sequence_parallel=False,
            ),
            cache_config=CacheConfig(num_gpu_blocks=32),
            scheduler_config=SchedulerConfig(
                max_num_seqs=8, max_num_batched_tokens=256, async_scheduling=True
            ),
            compilation_config=CompilationConfig(
                use_cudagraph=True, cudagraph_capture_sizes=(1, 2, 4, 8)
            ),
            kernel_config=KernelConfig(moe_backend="marlin"),
        )
        worker = GPUWorker(cfg, local_rank=0, distributed=False, layer_indices=[0, 2, 3])
        worker.load_model()
        worker.initialize_cache(128)
        worker.capture_model()

        engine = EngineCore(cfg, worker, freeze_gc=False)
        prompt = [0, 100, 200, 300, 400, 500]
        engine.add_request("g1", prompt, SamplingParams(max_tokens=6, temperature=0.0, ignore_eos=True))
        engine.add_request("s1", prompt, SamplingParams(max_tokens=6, temperature=0.7, top_p=0.9, seed=7, ignore_eos=True))
        engine.add_request("abort_me", prompt, SamplingParams(max_tokens=10, temperature=0.0, ignore_eos=True))

        collected: dict[str, list[int]] = {"g1": [], "s1": [], "abort_me": []}
        step_idx = 0
        while engine.has_work():
            if step_idx == 2:
                engine.abort_request("abort_me")
            events, _stats = engine.step()
            for rid, toks, _reason in events:
                if rid in collected:
                    collected[rid].extend(toks)
            step_idx += 1
            assert step_idx < 30

        assert len(collected["g1"]) == 6
        assert len(collected["s1"]) == 6
        assert engine.overlapped_steps >= 2, f"Expected async overlap, got {engine.overlapped_steps}"
        stats = engine.kv_manager.coordinator.statistics()
        assert stats["num_used_blocks"] == 0, stats
        assert stats["num_free_blocks"] == stats["num_gpu_blocks"]
        print(
            f"[PASS] EngineCore AsyncScheduler GPU run: overlapped={engine.overlapped_steps}, "
            f"g1={collected['g1']}, s1={collected['s1']}, zero_leaks=True"
        )

        # ---- End-to-end OpenAI FastAPI + ZMQ IPC test backed by real EngineCore ----
        with tempfile.TemporaryDirectory(prefix="dsv4_p3_ipc_") as td:
            ipc_dir = Path(td)
            bridge = ZmqEndpoint(ipc_dir)
            bridge.mark_ready(
                {"status": "ready", "max_model_len": 1024, "vocab_size": cfg.model_config.vocab_size}
            )
            client_err: list[BaseException] = []

            def _run_http_client():
                try:
                    async_llm = AsyncLLM(MODEL_DIR, ipc_dir, "dsv4", default_max_model_len=1024)
                    app = create_app(async_llm)
                    with TestClient(app) as client:
                        assert client.get("/health").status_code == 200
                        models = client.get("/v1/models").json()
                        assert models["data"][0]["id"] == "dsv4"

                        tok_res = client.post("/tokenize", json={"prompt": "Hello DeepSeek"}).json()
                        assert tok_res["count"] >= 2

                        # Non-streaming completion
                        r1 = client.post(
                            "/v1/completions",
                            json={
                                "model": "dsv4",
                                "prompt": "Hello",
                                "max_tokens": 5,
                                "temperature": 0.0,
                                "ignore_eos": True,
                            },
                        )
                        assert r1.status_code == 200, r1.text
                        d1 = r1.json()
                        assert d1["usage"]["completion_tokens"] == 5, d1

                        # Streaming chat completion with include_usage=True (vllm bench serve contract)
                        with client.stream(
                            "POST",
                            "/v1/chat/completions",
                            json={
                                "model": "dsv4",
                                "messages": [{"role": "user", "content": "Hi"}],
                                "max_tokens": 4,
                                "temperature": 0.6,
                                "seed": 42,
                                "ignore_eos": True,
                                "stream": True,
                                "stream_options": {"include_usage": True},
                            },
                        ) as resp:
                            assert resp.status_code == 200
                            chunks = []
                            done_seen = False
                            for line in resp.iter_lines():
                                if not line or not line.startswith("data: "):
                                    continue
                                payload = line[6:]
                                if payload == "[DONE]":
                                    done_seen = True
                                    break
                                chunks.append(json.loads(payload))
                            assert done_seen
                            assert chunks[-1]["choices"] == []
                            assert chunks[-1]["usage"]["completion_tokens"] == 4

                        client.post("/shutdown")
                except BaseException as exc:
                    client_err.append(exc)
                    bridge.stop_requested = True

            th = threading.Thread(target=_run_http_client, daemon=True)
            th.start()
            try:
                stop_loop = False
                while not stop_loop and not bridge.stop_requested:
                    cmds = bridge.poll(block=(not engine.has_work()))
                    for cmd in cmds:
                        if cmd[0] == "add":
                            _, rid, tids, max_toks, skw = cmd
                            engine.add_request(rid, tids, SamplingParams(max_tokens=max_toks, **skw))
                        elif cmd[0] == "cancel":
                            engine.abort_request(cmd[1])
                        elif cmd[0] == "stop":
                            stop_loop = True
                    if engine.has_work():
                        ev, _ = engine.step()
                        bridge.publish_events(ev)
                th.join(timeout=15)
                if client_err:
                    raise client_err[0]
                assert not th.is_alive(), "HTTP client thread did not exit cleanly"
            finally:
                bridge.close()
        engine.close()
        print("[PASS] OpenAI FastAPI + ZMQ IPC (/health, /v1/models, /tokenize, /v1/completions, /v1/chat/completions SSE)")
    finally:
        destroy_model_parallel()


if __name__ == "__main__":
    test_detokenizer_and_stop_filter()
    test_adaptive_k_policy()
    test_engine_core_and_openai_zmq_gpu()
    assert "vllm" not in sys.modules
    print("ALL PHASE 3 VERIFICATIONS PASSED!")

