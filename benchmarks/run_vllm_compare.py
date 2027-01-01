"""Paired 8x RTX 5090 `vllm bench serve` comparison harness: vLLM 0.28.0 vs dsv4_vllm.

Usage (only when all 8 GPUs are idle):
    python3 benchmarks/run_vllm_compare.py --suite all \
      --output-dir benchmarks/results/full_8x5090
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
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path("/data/syh/models/DeepSeek-V4-Flash-0731")
ALL_TARGETS: tuple[str, ...] = (
    "vllm-dp4-marlin",
    "vllm-dp4-deepgemm",
    "dsv4-vllm-sm120fp4",
    "vllm-dp4-marlin-dspark",
    "vllm-dp4-deepgemm-dspark",
    "dsv4-vllm-sm120fp4-dspark",
)
SHAREGPT_PATH = Path("/data/syh/infra/stage1/tp8-vllm-speed-sweep/sharegpt.json")


def check_gpus_idle(max_used_mib: int = 500) -> list[tuple[str, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    busy = []
    for line in out.strip().splitlines():
        idx, mem = [x.strip() for x in line.split(",")]
        if int(mem) > max_used_mib:
            busy.append((idx, int(mem)))
    return busy


def wait_gpus_clear(max_used_mib: int = 500, timeout_s: int = 60) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if not check_gpus_idle(max_used_mib):
            return
        time.sleep(2.0)
    raise TimeoutError(f"GPU memory still in use after {timeout_s}s: {check_gpus_idle(max_used_mib)}")


def wait_healthy(port: int, proc: subprocess.Popen, log_path: Path, timeout_s: int = 600) -> None:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text()[-2000:] if log_path.exists() else ""
            raise RuntimeError(f"Server exited prematurely with rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Server on port {port} did not become healthy within {timeout_s}s")


def server_command(
    target: str,
    port: int,
    master_port: int,
    *,
    dsv4_prefill_a2a: bool = True,
    dsv4_prefill_tbo: bool = True,
    vllm_compile: bool = False,
    dspark_policy: str = "fixed3",
) -> list[str]:
    if target in (
        "vllm-dp4-marlin",
        "vllm-dp4-deepgemm",
        "vllm-dp4-marlin-dspark",
        "vllm-dp4-deepgemm-dspark",
    ):
        # Match the configured budget and base capture list. Effective buckets can differ.
        vllm_cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(MODEL_DIR),
            "--served-model-name", "dsv4",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--tensor-parallel-size", "4",
            "--data-parallel-size", "2",
            "--enable-expert-parallel",
            "--max-model-len", "9216",
            "--max-num-seqs", "128",
            "--max-num-batched-tokens", "2048",
            "--gpu-memory-utilization", "0.91" if target.endswith("-dspark") else "0.94",
            "--kv-cache-dtype", "fp8",
            "--block-size", "256",
            "--tokenizer-mode", "deepseek_v4",
            "--attention-config", '{"indexer_kv_dtype":"fp8"}',
            "--compilation-config", (
                '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128]}'
                if vllm_compile
                else '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128]}'
            ),
            "--no-enable-prefix-caching",
            "--disable-custom-all-reduce",
            "--api-server-count", "1",
        ]
        if "marlin" in target:
            vllm_cmd += ["--moe-backend", "marlin"]
        else:
            vllm_cmd += ["--moe-backend", "deep_gemm"]
        if target.endswith("-dspark"):
            vllm_cmd += [
                "--speculative-config",
                '{"method": "dspark", "num_speculative_tokens": 3}',
            ]
        return vllm_cmd
    base = [
        sys.executable, "-m", "dsv4_vllm.entrypoints.openai.launcher",
        str(MODEL_DIR),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--master-port", str(master_port),
        "--served-model-name", "dsv4",
        "--max-model-len", "9216",
        "--gpu-memory-utilization", "0.91" if target.endswith("-dspark") else "0.94",
        "--ep-reduce-dtype", "bf16",
        "--tp-reduce-dtype", "bf16",
        "--enable-prefill-tbo" if dsv4_prefill_tbo else "--no-enable-prefill-tbo",
    ]
    if target == "dsv4-vllm-sm120fp4":
        return base + [
            "--prefill-token-budget", "2048",
            "--moe-backend", "sm120_fp4",
            "--fuse-mhc-fp8",
            "--enable-fp8-comm",
            "--enable-prefill-a2a" if dsv4_prefill_a2a else "--no-enable-prefill-a2a",
        ]
    if target == "dsv4-vllm-sm120fp4-dspark":
        return base + [
            "--prefill-token-budget", "2048",
            "--moe-backend", "sm120_fp4",
            "--fuse-mhc-fp8",
            "--enable-fp8-comm",
            "--enable-prefill-a2a" if dsv4_prefill_a2a else "--no-enable-prefill-a2a",
            "--dspark",
            "--dspark-tokens", "3",
            # Keep speculation on through C128 in the matched fixed-K track.
            *(["--adaptive-k", "--dspark-max-batch", "64"] if dspark_policy == "adaptive"
              else ["--dspark-max-batch", "128"]),
        ]
    raise ValueError(f"Unknown target: {target!r}")


def suite_cases(suite: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    if suite in ("pareto", "all"):
        for c, n in ((1, 8), (4, 16), (16, 48), (64, 128), (128, 256)):
            cases.append(
                {
                    "name": f"pareto_c{c}_in512_out256",
                    "args": [
                        "--backend", "openai",
                        "--endpoint", "/v1/completions",
                        "--dataset-name", "random",
                        "--random-input-len", "512",
                        "--random-output-len", "256",
                        "--num-prompts", str(n),
                        "--max-concurrency", str(c),
                        "--ignore-eos",
                        "--temperature", "0.0",
                    ],
                }
            )
    if suite in ("longctx-4k", "all"):
        cases.append(
            {
                "name": "longctx_c32_in4096_out256",
                "args": [
                    "--backend", "openai",
                    "--endpoint", "/v1/completions",
                    "--dataset-name", "random",
                    "--random-input-len", "4096",
                    "--random-output-len", "256",
                    "--num-prompts", "64",
                    "--max-concurrency", "32",
                    "--ignore-eos",
                    "--temperature", "0.0",
                ],
            }
        )
    if suite in ("sharegpt-qps", "all") and SHAREGPT_PATH.exists():
        for qps in (4.0, 8.0, 16.0):
            cases.append(
                {
                    "name": f"sharegpt_qps{qps:g}",
                    "args": [
                        "--backend", "openai-chat",
                        "--endpoint", "/v1/chat/completions",
                        "--dataset-name", "sharegpt",
                        "--dataset-path", str(SHAREGPT_PATH),
                        "--num-prompts", "100",
                        "--request-rate", str(qps),
                        "--temperature", "0.6",
                        "--top-p", "0.95",
                    ],
                }
            )
    if suite in ("temp06", "all"):
        for c, n in ((1, 8), (16, 48)):
            cases.append(
                {
                    "name": f"stoch_t06_c{c}_in512_out256",
                    "args": [
                        "--backend", "openai",
                        "--endpoint", "/v1/completions",
                        "--dataset-name", "random",
                        "--random-input-len", "512",
                        "--random-output-len", "256",
                        "--num-prompts", str(n),
                        "--max-concurrency", str(c),
                        "--ignore-eos",
                        "--temperature", "0.6",
                        "--top-p", "0.95",
                    ],
                }
            )
    return cases


def main() -> None:
    p = argparse.ArgumentParser(description="Paired 8x5090 vllm bench serve suite")
    p.add_argument(
        "--targets",
        nargs="+",
        choices=ALL_TARGETS,
        default=list(ALL_TARGETS),
    )
    p.add_argument(
        "--suite",
        choices=("pareto", "sharegpt-qps", "longctx-4k", "temp06", "all"),
        default="all",
    )
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--master-port", type=int, default=29610)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "benchmarks/results/latest")
    p.add_argument("--skip-gpu-check", action="store_true")
    p.add_argument("--dsv4-prefill-a2a", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dsv4-prefill-tbo", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--vllm-compile", action="store_true")
    p.add_argument("--dspark-policy", choices=("fixed3", "adaptive"), default="fixed3",
                   help="DSV4 only. vLLM always uses fixed K=3. Use separate output directories.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--startup-timeout", type=int, default=1800)
    args = p.parse_args()

    if not args.skip_gpu_check:
        busy = check_gpus_idle()
        if busy:
            raise RuntimeError(
                f"Refusing to run 8-GPU benchmark while GPUs are occupied: {busy}."
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.suite in ("sharegpt-qps", "all") and not SHAREGPT_PATH.is_file():
        raise FileNotFoundError(SHAREGPT_PATH)
    cases = suite_cases(args.suite)
    summary: list[dict[str, Any]] = []

    for t_idx, target in enumerate(args.targets):
        port = args.port + t_idx
        mport = args.master_port + t_idx
        policy = "off"
        if target.endswith("-dspark"):
            policy = args.dspark_policy if target.startswith("dsv4-") else "fixed3"
        label = f"{target}-{policy}" if policy != "off" else target
        log_path = args.output_dir / f"{label}.server.log"
        cmd = server_command(
            target, port, mport, dsv4_prefill_a2a=args.dsv4_prefill_a2a,
            dsv4_prefill_tbo=args.dsv4_prefill_tbo,
            vllm_compile=args.vllm_compile, dspark_policy=args.dspark_policy,
        )
        (args.output_dir / f"{label}.command.json").write_text(json.dumps(cmd, indent=2))
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
        print(f"\n=== Launching {target} on port {port} ===", flush=True)
        with log_path.open("w") as logf:
            proc = subprocess.Popen(
                cmd,
                stdout=logf,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        try:
            wait_healthy(port, proc, log_path, args.startup_timeout)
            print(f"[READY] {target}", flush=True)
            for case in cases:
                out_file = f"{label}__{case['name']}.json"
                bcmd = [
                    sys.executable, "-m", "vllm.entrypoints.cli.main", "bench", "serve",
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--model", str(MODEL_DIR),
                    "--served-model-name", "dsv4",
                    "--seed", str(args.seed),
                    "--save-result",
                    "--result-dir", str(args.output_dir),
                    "--result-filename", out_file,
                    *case["args"],
                ]
                print(f"  -> Running {case['name']} ...", flush=True)
                load_before = os.getloadavg()
                subprocess.run(bcmd, check=True)
                load_after = os.getloadavg()
                data = json.loads((args.output_dir / out_file).read_text())
                row = {
                    "target": target,
                    "policy": policy,
                    "seed": args.seed,
                    "host_load_before": load_before,
                    "host_load_after": load_after,
                    "client_command": bcmd,
                    "case": case["name"],
                    "completed": data["completed"],
                    "failed": data["failed"],
                    "out_tok_s": round(data["output_throughput"], 2),
                    "tot_tok_s": round(data["total_token_throughput"], 2),
                    "mean_ttft_ms": round(data["mean_ttft_ms"], 2),
                    "p99_ttft_ms": round(data["p99_ttft_ms"], 2),
                    "mean_tpot_ms": round(data["mean_tpot_ms"], 2),
                    "p99_itl_ms": round(data["p99_itl_ms"], 2),
                }
                summary.append(row)
                (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
                if row["failed"] or row["completed"] != int(bcmd[bcmd.index("--num-prompts") + 1]):
                    raise RuntimeError(f"Incomplete run: {row}")
                print(
                    f"     [{target} | {case['name']}] out={row['out_tok_s']} tok/s, "
                    f"tot={row['tot_tok_s']} tok/s, TTFT={row['mean_ttft_ms']}ms, "
                    f"TPOT={row['mean_tpot_ms']}ms, P99_ITL={row['p99_itl_ms']}ms, failed={row['failed']}",
                    flush=True,
                )
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            wait_gpus_clear()

    md_lines = [
        "| Target | DSpark | Case | Out tok/s | Total tok/s | Mean TTFT (ms) | Mean TPOT (ms) | P99 ITL (ms) | Failed |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        md_lines.append(
            f"| {r['target']} | {r['policy']} | {r['case']} | {r['out_tok_s']} | {r['tot_tok_s']} | "
            f"{r['mean_ttft_ms']} | {r['mean_tpot_ms']} | {r['p99_itl_ms']} | {r['failed']} |"
        )
    (args.output_dir / "summary.md").write_text("\n".join(md_lines) + "\n")
    print("\n" + "\n".join(md_lines), flush=True)


if __name__ == "__main__":
    main()
