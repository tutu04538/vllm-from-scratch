"""Same-day paired `vllm bench serve` suite: self-developed OpenAI+ZMQ vs vLLM 0.28.0.

Runs each server sequentially on the exact same 8xRTX 5090 host, verifying all
8 GPUs are completely idle before launching any server, and drives identical
`vllm bench serve` workloads against:
  1. `vllm-dp4-marlin`       (vLLM 0.28.0, TP4 x DP2 x EP8, Marlin, FP8 KV)
  2. `minivllm-openai`       (5090-dpsk-0731 FastAPI + ZMQ IPC, BF16 TP/EP)
  3. `minivllm-openai-dspark`(5090-dpsk-0731 FastAPI + ZMQ IPC + DSpark K=3, max_batch=16)
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")
SHAREGPT_PATH = Path("/data/syh/infra/stage1/tp8-vllm-speed-sweep/sharegpt.json")
VLLM_CMD_JSON = Path(
    "/data/syh/infra/stage1/tp8-vllm-speed-sweep/dp4-marlin-tuned/command.json"
)
REPO_ROOT = Path("/data/syh/infra/vllm-from-scratch")


def check_gpus_idle() -> list[str]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    return [line.strip() for line in out.splitlines() if line.strip()]


def wait_gpus_idle(timeout_s: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        busy = check_gpus_idle()
        if not busy:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPUs are still occupied: {busy}")
        time.sleep(2.0)


def wait_health(port: int, proc: subprocess.Popen, timeout_s: float = 360.0) -> float:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"Server process exited prematurely with code {rc}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server on port {port} did not become healthy in {timeout_s}s")


def stop_server(proc: subprocess.Popen, port: int) -> None:
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/shutdown", method="POST")
        urllib.request.urlopen(req, timeout=2.0).read()
    except Exception:
        pass
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 25.0
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.5)
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    wait_gpus_idle(timeout_s=45.0)


def launch_server(name: str, port: int, out_dir: Path) -> tuple[subprocess.Popen, Path]:
    log_path = out_dir / f"server-{name}.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["MINIVLLM_COMPRESS_BACKEND"] = "triton"
    env["MINIVLLM_MHC_BACKEND"] = "triton"

    if name == "vllm-dp4-marlin":
        cmd = json.loads(VLLM_CMD_JSON.read_text())
        cmd[cmd.index("--port") + 1] = str(port)
    elif name == "minivllm-openai":
        cmd = [
            sys.executable,
            str(REPO_ROOT / "minivllm" / "entrypoints" / "serve_dsv4.py"),
            str(MODEL_DIR),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--served-model-name",
            "dsv4",
            "--master-port",
            str(29611 + (port % 100)),
            "--ep-reduce-dtype",
            "bf16",
            "--tp-reduce-dtype",
            "bf16",
            "--gpu-memory-utilization",
            "0.94",
            "--output",
            str(out_dir / f"stats-{name}"),
        ]
    elif name == "minivllm-openai-dspark":
        cmd = [
            sys.executable,
            str(REPO_ROOT / "minivllm" / "entrypoints" / "serve_dsv4.py"),
            str(MODEL_DIR),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--served-model-name",
            "dsv4",
            "--master-port",
            str(29651 + (port % 100)),
            "--ep-reduce-dtype",
            "bf16",
            "--tp-reduce-dtype",
            "bf16",
            "--gpu-memory-utilization",
            "0.94",
            "--dspark",
            "--dspark-verifier",
            "block",
            "--dspark-tokens",
            "3",
            "--dspark-max-batch",
            "16",
            "--output",
            str(out_dir / f"stats-{name}"),
        ]
    else:
        raise ValueError(f"Unknown server config: {name}")

    log_f = log_path.open("w")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc, log_path


def run_bench_case(
    server_name: str,
    port: int,
    case: dict,
    out_dir: Path,
) -> dict:
    case_id = case["id"]
    result_file = f"{server_name}__{case_id}.json"
    backend = case.get("backend", "openai")
    endpoint = case.get("endpoint", "/v1/completions")

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "serve",
        "--backend",
        backend,
        "--endpoint",
        endpoint,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        str(MODEL_DIR),
        "--served-model-name",
        "dsv4",
        "--tokenizer",
        str(MODEL_DIR),
        "--tokenizer-mode",
        "deepseek_v4",
        "--seed",
        "42",
        "--metric-percentiles",
        "50,90,99",
        "--num-warmups",
        str(case.get("num_warmups", 4)),
        "--save-result",
        "--result-dir",
        str(out_dir),
        "--result-filename",
        result_file,
    ]
    cmd.extend(case["args"])

    print(f"\n>>> [{server_name}] Running case {case_id} ...", flush=True)
    res = subprocess.run(cmd, text=True, capture_output=True, timeout=case.get("timeout", 900))
    (out_dir / f"{server_name}__{case_id}.log").write_text(
        res.stdout + "\n---STDERR---\n" + res.stderr
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Case {server_name}/{case_id} failed (rc={res.returncode}):\n"
            f"{res.stdout[-1200:]}\n{res.stderr[-1200:]}"
        )
    data = json.loads((out_dir / result_file).read_text())
    print(
        f"    completed={data['completed']}/{data.get('completed', 0) + data.get('failed', 0)} "
        f"out_tok_s={data['output_throughput']:.1f} "
        f"tot_tok_s={data['total_token_throughput']:.1f} "
        f"req_s={data['request_throughput']:.2f} "
        f"TTFT(p50/p99)={data['median_ttft_ms']:.1f}/{data['p99_ttft_ms']:.1f}ms "
        f"TPOT(p50/p99)={data['median_tpot_ms']:.2f}/{data['p99_tpot_ms']:.2f}ms "
        f"ITL(p50/p99)={data['median_itl_ms']:.2f}/{data['p99_itl_ms']:.2f}ms",
        flush=True,
    )
    return data


def build_cases() -> list[dict]:
    return [
        # --- Suite 1: ShareGPT Online Serving QPS Sweep (temp=0.6, top_p=0.95, natural EOS) ---
        {
            "id": "sharegpt_qps2",
            "servers": ("vllm-dp4-marlin", "minivllm-openai", "minivllm-openai-dspark"),
            "args": [
                "--dataset-name", "sharegpt",
                "--dataset-path", str(SHAREGPT_PATH),
                "--num-prompts", "160",
                "--request-rate", "2",
                "--temperature", "0.6",
                "--top-p", "0.95",
                "--goodput", "ttft:1000", "itl:50",
            ],
        },
        {
            "id": "sharegpt_qps4",
            "servers": ("vllm-dp4-marlin", "minivllm-openai", "minivllm-openai-dspark"),
            "args": [
                "--dataset-name", "sharegpt",
                "--dataset-path", str(SHAREGPT_PATH),
                "--num-prompts", "200",
                "--request-rate", "4",
                "--temperature", "0.6",
                "--top-p", "0.95",
                "--goodput", "ttft:1000", "itl:50",
            ],
        },
        {
            "id": "sharegpt_qps8",
            "servers": ("vllm-dp4-marlin", "minivllm-openai"),
            "args": [
                "--dataset-name", "sharegpt",
                "--dataset-path", str(SHAREGPT_PATH),
                "--num-prompts", "256",
                "--request-rate", "8",
                "--temperature", "0.6",
                "--top-p", "0.95",
                "--goodput", "ttft:1000", "itl:50",
            ],
        },
        {
            "id": "sharegpt_inf",
            "servers": ("vllm-dp4-marlin", "minivllm-openai"),
            "args": [
                "--dataset-name", "sharegpt",
                "--dataset-path", str(SHAREGPT_PATH),
                "--num-prompts", "256",
                "--request-rate", "inf",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
        # --- Suite 2: Pareto Concurrency Sweep (512 in / 512 out, ignore_eos, temp=0.6) ---
        {
            "id": "pareto_512_c1",
            "servers": ("vllm-dp4-marlin", "minivllm-openai", "minivllm-openai-dspark"),
            "num_warmups": 1,
            "args": [
                "--dataset-name", "random",
                "--random-input-len", "512",
                "--random-output-len", "512",
                "--num-prompts", "4",
                "--max-concurrency", "1",
                "--ignore-eos",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
        {
            "id": "pareto_512_c4",
            "servers": ("vllm-dp4-marlin", "minivllm-openai", "minivllm-openai-dspark"),
            "num_warmups": 2,
            "args": [
                "--dataset-name", "random",
                "--random-input-len", "512",
                "--random-output-len", "512",
                "--num-prompts", "16",
                "--max-concurrency", "4",
                "--ignore-eos",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
        {
            "id": "pareto_512_c16",
            "servers": ("vllm-dp4-marlin", "minivllm-openai", "minivllm-openai-dspark"),
            "num_warmups": 4,
            "args": [
                "--dataset-name", "random",
                "--random-input-len", "512",
                "--random-output-len", "512",
                "--num-prompts", "48",
                "--max-concurrency", "16",
                "--ignore-eos",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
        {
            "id": "pareto_512_c64",
            "servers": ("vllm-dp4-marlin", "minivllm-openai", "minivllm-openai-dspark"),
            "num_warmups": 4,
            "args": [
                "--dataset-name", "random",
                "--random-input-len", "512",
                "--random-output-len", "512",
                "--num-prompts", "128",
                "--max-concurrency", "64",
                "--ignore-eos",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
        {
            "id": "pareto_512_c128",
            "servers": ("vllm-dp4-marlin", "minivllm-openai"),
            "num_warmups": 4,
            "args": [
                "--dataset-name", "random",
                "--random-input-len", "512",
                "--random-output-len", "512",
                "--num-prompts", "256",
                "--max-concurrency", "128",
                "--ignore-eos",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
        # --- Suite 3: Long-Context 4K Mixed Prefill/Decode Tail Latency ---
        {
            "id": "long4k_c16",
            "servers": ("vllm-dp4-marlin", "minivllm-openai"),
            "num_warmups": 2,
            "args": [
                "--dataset-name", "random",
                "--random-input-len", "4096",
                "--random-output-len", "256",
                "--num-prompts", "48",
                "--max-concurrency", "16",
                "--ignore-eos",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
        # --- Suite 4: ShareGPT Low-Concurrency DSpark (Greedy vs Non-Zero Temp) ---
        {
            "id": "sharegpt_c1_greedy",
            "servers": ("vllm-dp4-marlin", "minivllm-openai", "minivllm-openai-dspark"),
            "num_warmups": 1,
            "args": [
                "--dataset-name", "sharegpt",
                "--dataset-path", str(SHAREGPT_PATH),
                "--num-prompts", "12",
                "--max-concurrency", "1",
                "--temperature", "0.0",
            ],
        },
        {
            "id": "sharegpt_c1_temp06",
            "servers": ("vllm-dp4-marlin", "minivllm-openai", "minivllm-openai-dspark"),
            "num_warmups": 1,
            "args": [
                "--dataset-name", "sharegpt",
                "--dataset-path", str(SHAREGPT_PATH),
                "--num-prompts", "12",
                "--max-concurrency", "1",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
        {
            "id": "sharegpt_c4_temp06",
            "servers": ("vllm-dp4-marlin", "minivllm-openai", "minivllm-openai-dspark"),
            "num_warmups": 2,
            "args": [
                "--dataset-name", "sharegpt",
                "--dataset-path", str(SHAREGPT_PATH),
                "--num-prompts", "24",
                "--max-concurrency", "4",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
        # --- Suite 5: /v1/chat/completions OpenAI Chat Endpoint Verification ---
        {
            "id": "chat_sharegpt_c8",
            "backend": "openai-chat",
            "endpoint": "/v1/chat/completions",
            "servers": ("vllm-dp4-marlin", "minivllm-openai"),
            "num_warmups": 2,
            "args": [
                "--dataset-name", "sharegpt",
                "--dataset-path", str(SHAREGPT_PATH),
                "--num-prompts", "32",
                "--max-concurrency", "8",
                "--temperature", "0.6",
                "--top-p", "0.95",
            ],
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=38500)
    parser.add_argument(
        "--servers",
        nargs="+",
        default=["minivllm-openai", "minivllm-openai-dspark", "vllm-dp4-marlin"],
    )
    parser.add_argument("--only-cases", nargs="*", default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    if args.only_cases:
        allowed = set(args.only_cases)
        cases = [c for c in cases if c["id"] in allowed]

    summary: dict[str, dict] = {}
    for server_name in args.servers:
        server_cases = [c for c in cases if server_name in c["servers"]]
        if not server_cases:
            continue
        busy = check_gpus_idle()
        if busy:
            raise RuntimeError(
                f"Refusing to start {server_name}: GPUs currently occupied: {busy}"
            )
        print(f"\n================ Starting {server_name} ================", flush=True)
        proc, log_path = launch_server(server_name, args.port, args.out_dir)
        try:
            startup_s = wait_health(args.port, proc, timeout_s=420.0)
            print(f"[{server_name}] Healthy in {startup_s:.1f}s (log: {log_path})", flush=True)
            summary[server_name] = {"startup_s": startup_s, "cases": {}}
            for case in server_cases:
                data = run_bench_case(server_name, args.port, case, args.out_dir)
                summary[server_name]["cases"][case["id"]] = {
                    "completed": data["completed"],
                    "failed": data.get("failed", 0),
                    "duration_s": data["duration"],
                    "total_input_tokens": data["total_input_tokens"],
                    "total_output_tokens": data["total_output_tokens"],
                    "request_throughput": data["request_throughput"],
                    "output_throughput": data["output_throughput"],
                    "total_token_throughput": data["total_token_throughput"],
                    "request_goodput": data.get("request_goodput"),
                    "p50_ttft_ms": data.get("p50_ttft_ms", data.get("median_ttft_ms")),
                    "p90_ttft_ms": data.get("p90_ttft_ms"),
                    "p99_ttft_ms": data.get("p99_ttft_ms"),
                    "p50_tpot_ms": data.get("p50_tpot_ms", data.get("median_tpot_ms")),
                    "p90_tpot_ms": data.get("p90_tpot_ms"),
                    "p99_tpot_ms": data.get("p99_tpot_ms"),
                    "p50_itl_ms": data.get("p50_itl_ms", data.get("median_itl_ms")),
                    "p90_itl_ms": data.get("p90_itl_ms"),
                    "p99_itl_ms": data.get("p99_itl_ms"),
                }
                (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        finally:
            print(f"[{server_name}] Stopping server ...", flush=True)
            stop_server(proc, args.port)
            print(f"[{server_name}] Stopped and GPUs verified idle.", flush=True)

    print(f"\nAll benchmarks completed! Summary saved to {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
