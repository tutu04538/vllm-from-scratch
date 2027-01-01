"""Reproduce the README chat benchmarks on one idle eight-GPU node.

Run with PYTHONPATH=. from the repository root. --check-inputs only needs CPU.
Both servers get the same message text, scheduling trace and generation limits.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import socket
import statistics
import subprocess
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import aiohttp

from benchmarks.run_vllm_compare import (
    MODEL_DIR, SHAREGPT_PATH, check_gpus_idle, server_command, wait_gpus_clear,
    wait_healthy,
)

TARGETS = {"dsv4": "dsv4-vllm-sm120fp4-dspark", "vllm": "vllm-dp4-deepgemm-dspark"}
CHAT = {"thinking": False, "enable_thinking": False}
NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL = re.compile(r"####[ \t]+\$?(" + NUMBER + r")")


def final_number(text: str) -> Decimal | None:
    """Score only a complete final answer line. Never salvage intermediate numbers."""
    lines = text.rstrip().splitlines()
    match = FINAL.fullmatch(lines[-1].strip()) if lines else None
    return Decimal(match[1].replace(",", "")) if match else None


@dataclass
class Example:
    messages: list[dict[str, str]]
    size: int
    gold: Decimal | None = None


def routing_check(examples: list[Example]) -> dict:
    """CPU simulation of queued DP2 bursts. No arrivals or completions within a burst."""
    from benchmarks.check_dp_routing import peak_tokens

    rng = random.Random(42)
    sizes = [x.size for x in examples]
    batches = [rng.sample(sizes, 32) for _ in range(500)]
    return {
        name: statistics.mean(peak_tokens(batch, paired) for batch in batches)
        for name, paired in (("single_arrival", False), ("paired_arrivals", True))
    }


def inputs(gsm8k: Path, sharegpt: Path, output: Path):
    from dsv4_vllm.v1.engine.async_llm import AsyncLLM
    from vllm.tokenizers.deepseek_v4 import DeepseekV4Tokenizer

    engine = AsyncLLM(MODEL_DIR, output, "dsv4")
    reference = DeepseekV4Tokenizer.from_pretrained(str(MODEL_DIR))
    manifest = {}

    def prepare(name, items):
        examples = []
        digest = hashlib.sha256()
        for i, (prompt, gold) in enumerate(items):
            messages = [{"role": "user", "content": prompt}]
            ids = engine.encode_chat(messages, CHAT)
            other = reference.apply_chat_template(messages, **CHAT)
            if ids != other or not 0 < len(ids) <= 9216 - 512:
                raise ValueError(f"{name} template mismatch or invalid length at {i}")
            digest.update(json.dumps(ids).encode() + b"\n")
            examples.append(Example(messages, len(ids), gold))
        manifest[name] = dict(n=len(examples), prompt_tokens=sum(x.size for x in examples),
                              token_sha256=digest.hexdigest(),
                              dp2_peak_tokens=routing_check(examples))
        return examples

    questions = []
    seen = set()
    for line in gsm8k.read_text().splitlines():
        row = json.loads(line)
        gold = final_number(row["answer"])
        if gold is None or row["question"] in seen:
            raise ValueError(f"Missing gold or duplicate question at {len(questions)}")
        seen.add(row["question"])
        prompt = (
            "Solve the following math problem step by step. "
            "At the end, output the final numeric answer on its own line "
            "in the exact format `#### <number>`.\n\n"
            f"Question: {row['question']}"
        )
        questions.append((prompt, gold))
    if len(questions) != 1319:
        raise ValueError("Use all 1,319 items from the GSM8K main test split")
    math_set = prepare("gsm8k", questions)
    rows = json.loads(sharegpt.read_bytes())
    random.Random(42).shuffle(rows)
    chats = {}
    for row in rows:
        turns = row.get("conversations")
        if not turns or turns[0].get("from") not in ("human", "user"):
            continue
        text = turns[0].get("value")
        if not isinstance(text, str) or not 25 <= len(text) <= 120000:
            continue
        if 32 <= len(engine.tokenizer.encode(text, add_special_tokens=False).ids) <= 2048:
            chats[text] = None
        if len(chats) == 576:
            break
    if len(chats) != 576:
        raise ValueError("Need 576 distinct first turns")
    chat_set = prepare("sharegpt", chats.items())
    (output / "inputs.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)
    return math_set, chat_set


async def measure(client, url, examples, case, rep, path):
    """Stream both suites. Count only nonempty text when measuring TTFT."""
    limit = asyncio.Semaphore(64)
    gsm = case == "gsm8k"
    budget = 512 if gsm else (12 if case == "warm" else 128)
    rng = random.Random(42 + rep)
    clock = time.perf_counter

    async def send(i, example, offset):
        if offset:
            await asyncio.sleep(max(0.0, start + offset - clock()))
        async with limit:
            body = dict(
                model="dsv4", messages=example.messages, chat_template_kwargs=CHAT,
                temperature=0.0 if gsm else 0.6, top_p=1.0 if gsm else 0.95, top_k=-1,
                max_tokens=budget, ignore_eos=not gsm, seed=42 + 1024 * rep + i,
                stream=True, stream_options={"include_usage": True},
            )
            pieces = []
            usage = {}
            reason = None
            done = False
            first = None
            t0 = clock()
            async with client.post(url, json=body) as response:
                response.raise_for_status()
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if event.get("usage"):
                        usage = event["usage"]
                    if event.get("choices"):
                        choice = event["choices"][0]
                        text = choice["delta"].get("content")
                        if text:
                            first = first or clock()
                            pieces.append(text)
                        reason = choice.get("finish_reason") or reason
            end = clock()
            n = usage.get("completion_tokens", 0)
            if (not done or usage.get("prompt_tokens") != example.size or not 0 < n <= budget
                    or reason not in ("stop", "length") or (not gsm and n != budget)):
                raise RuntimeError(f"{case} request {i}: invalid stream, {reason=}, {usage=}")
            row = dict(index=i, input=example.size, output=n, finish=reason,
                       latency_ms=(end - t0) * 1000)
            if gsm:
                pred = final_number("".join(pieces))
                row.update(valid_format=pred is not None,
                           correct=reason == "stop" and pred == example.gold)
            else:
                if first is None or reason != "length":
                    raise RuntimeError(f"{case} request {i}: empty or early stop")
                row.update(ttft_ms=(first - t0) * 1000, tpot_ms=(end - first) * 1000 / (n - 1))
            return row

    tasks = []
    delay = 0.0
    for i, item in enumerate(examples):
        tasks.append(send(i, item, delay))
        if case == "qps8":
            delay += rng.expovariate(8)
    start = clock()
    rows = await asyncio.gather(*tasks)
    elapsed = clock() - start
    output = sum(r["output"] for r in rows)
    result = dict(case=case, rep=rep, requests=len(rows), elapsed_s=elapsed,
                  prompt_tokens=sum(r["input"] for r in rows), output_tokens=output,
                  output_tps=output / elapsed)
    if gsm:
        result.update(correct=sum(r["correct"] for r in rows),
                      truncated=sum(r["finish"] == "length" for r in rows),
                      invalid_format=sum(not r["valid_format"] for r in rows))
    else:
        for metric in ("ttft_ms", "tpot_ms"):
            samples = sorted(r[metric] for r in rows)
            result[metric] = statistics.mean(samples)
            result["p95_" + metric] = samples[math.ceil(len(rows) * 0.95) - 1]
    if case != "warm":
        (path / f"{case}-{rep}.json").write_text(json.dumps(dict(result, rows=rows)))
    print(path.name, result, flush=True)
    return result


async def suite(port, math_set, chat_set, path):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=True, limit=64),
        timeout=aiohttp.ClientTimeout(total=600),
    ) as client:
        for n in (1, 16, 64):
            await measure(client, url, chat_set[:n], "warm", 0, path)
        scores = {"qps8": [], "c64": []}
        for r in range(3):
            batch = chat_set[192*r:192*(r+1)]
            cases = [("qps8", batch[:64]), ("c64", batch[64:])]
            for name, items in (cases[::-1] if r == 1 else cases):
                scores[name].append(await measure(client, url, items, name, r, path))
        stats = {}
        for name, rounds in scores.items():
            stats[name] = {key: statistics.median(x[key] for x in rounds)
                           for key in ("output_tps", "ttft_ms", "p95_ttft_ms", "tpot_ms")}
        stats["gsm8k"] = await measure(client, url, math_set, "gsm8k", 0, path)
        (path / "summary.json").write_text(json.dumps(stats, indent=2))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run(name, output, datasets):
    busy = check_gpus_idle()
    if busy:
        raise RuntimeError(f"Benchmark requires eight idle GPUs, in use: {busy}")
    port = free_port()
    master = free_port()
    while master == port:
        master = free_port()
    cmd = server_command(TARGETS[name], port, master, dspark_policy="fixed3")
    if name == "vllm":
        cmd.extend(["--generation-config", "vllm", "--disable-uvicorn-access-log"])
    path = output / name
    path.mkdir()
    (path / "command.json").write_text(json.dumps(cmd, indent=2))
    log = path / "server.log"
    print(f"Starting {name} on port {port}", flush=True)
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_healthy(port, proc, log, timeout_s=1800)
        asyncio.run(suite(port, *datasets, path))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        wait_gpus_clear(timeout_s=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm8k", type=Path, required=True)
    parser.add_argument("--sharegpt", type=Path, default=SHAREGPT_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--targets", choices=list(TARGETS), nargs="+", default=list(TARGETS))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    datasets = inputs(args.gsm8k, args.sharegpt, args.output_dir)
    if not args.check_inputs:
        for name in args.targets:
            run(name, args.output_dir, datasets)


if __name__ == "__main__":
    main()
