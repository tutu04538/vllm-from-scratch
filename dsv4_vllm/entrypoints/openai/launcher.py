"""Unified launcher spawning isolated 8-GPU DPCoordinator + isolated CPU API server.

Usage:
    python -m dsv4_vllm.entrypoints.openai.launcher /data/syh/models/DeepSeek-V4-Flash-0731 \
        --port 8000 --served-model-name dsv4 --enable-fp8-comm --dspark --adaptive-k
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Launch dsv4_vllm OpenAI server + 8-GPU backend")
    p.add_argument("model", type=Path)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--served-model-name", type=str, default="dsv4")
    p.add_argument("--ipc-dir", type=Path, default=None)
    p.add_argument("--master-port", type=int, default=29500)
    p.add_argument("--single-gpu", action="store_true")
    p.add_argument("--isolated", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-model-len", type=int, default=9216)
    p.add_argument("--max-requests", type=int, default=128)
    p.add_argument("--prefill-token-budget", type=int, default=2048)
    p.add_argument("--dp-coalesce-ms", type=int, default=15,
                   help="Idle DP long-prompt pairing window in ms, 0 disables waiting")
    p.add_argument("--dp-prefill-defer-steps", type=int, default=14,
                   help="Maximum busy decode steps to defer a lone long prefill, 0 disables")
    p.add_argument("--blocks", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.94)
    p.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--dspark", action="store_true")
    p.add_argument("--dspark-verifier", choices=("block", "serial"), default="block")
    p.add_argument("--dspark-tokens", type=int, default=3)
    p.add_argument("--dspark-max-batch", type=int, default=16)
    p.add_argument("--adaptive-k", action="store_true")
    p.add_argument("--moe-backend", choices=("marlin", "deep_gemm", "deep_gemm_masked", "hybrid", "sm120_fp4"), default="marlin")
    p.add_argument("--mhc-backend", choices=("triton", "tilelang"), default="triton")
    p.add_argument("--compress-backend", choices=("triton", "cute"), default="triton")
    p.add_argument("--marlin-5090-tuned", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fuse-mhc-fp8", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enable-fp8-comm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enable-prefill-a2a", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--enable-prefill-tbo", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sequence-parallel", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ep-reduce-dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--tp-reduce-dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--default-temperature", type=float, default=1.0)
    p.add_argument("--numa-affinity", action=argparse.BooleanOptionalAction, default=True)
    return p


def main(args: argparse.Namespace) -> None:
    root = _repo_root()
    isolated_script = root / "benchmarks" / "isolated.py"
    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="dsv4_vllm_ipc_")
        if args.ipc_dir is None
        else None
    )
    ipc_dir = Path(tmp_ctx.name) if tmp_ctx is not None else args.ipc_dir
    ipc_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("NCCL_IB_DISABLE", "1")

    coord_args = [
        str(args.model),
        "--ipc-dir", str(ipc_dir),
        "--served-model-name", args.served_model_name,
        "--max-model-len", str(args.max_model_len),
        "--max-requests", str(args.max_requests),
        "--prefill-token-budget", str(args.prefill_token_budget),
        "--dp-coalesce-ms", str(args.dp_coalesce_ms),
        "--dp-prefill-defer-steps", str(args.dp_prefill_defer_steps),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--moe-backend", args.moe_backend,
        "--mhc-backend", args.mhc_backend,
        "--compress-backend", args.compress_backend,
        "--ep-reduce-dtype", args.ep_reduce_dtype,
        "--tp-reduce-dtype", args.tp_reduce_dtype,
        "--dspark-verifier", args.dspark_verifier,
        "--dspark-tokens", str(args.dspark_tokens),
        "--dspark-max-batch", str(args.dspark_max_batch),
    ]
    if args.blocks is not None:
        coord_args += ["--blocks", str(args.blocks)]
    if args.single_gpu:
        coord_args.append("--single-gpu")
    if args.enforce_eager:
        coord_args.append("--enforce-eager")
    if args.dspark:
        coord_args.append("--dspark")
    if args.adaptive_k:
        coord_args.append("--adaptive-k")
    coord_args.append("--marlin-5090-tuned" if args.marlin_5090_tuned else "--no-marlin-5090-tuned")
    coord_args.append("--fuse-mhc-fp8" if args.fuse_mhc_fp8 else "--no-fuse-mhc-fp8")
    coord_args.append("--enable-fp8-comm" if args.enable_fp8_comm else "--no-enable-fp8-comm")
    coord_args.append("--enable-prefill-a2a" if args.enable_prefill_a2a else "--no-enable-prefill-a2a")
    coord_args.append("--enable-prefill-tbo" if args.enable_prefill_tbo else "--no-enable-prefill-tbo")
    coord_args.append("--sequence-parallel" if args.sequence_parallel else "--no-sequence-parallel")
    coord_args.append("--async-scheduling" if args.async_scheduling else "--no-async-scheduling")
    coord_args.append("--enable-prefix-caching" if args.enable_prefix_caching else "--no-enable-prefix-caching")
    coord_args.append("--numa-affinity" if args.numa_affinity else "--no-numa-affinity")

    coord_args += ["--master-port", str(args.master_port)]
    if args.isolated:
        env["DSV4_ISOLATED"] = "1"
    coord_file = root / "dsv4_vllm" / "v1" / "engine" / "coordinator.py"
    # Master-Worker topology: DPCoordinator spawns DP=2 DPEngineCoreProcs,
    # each owning a MultiprocExecutor over TP=4 GPU WorkerProcs (no torchrun!).
    backend_cmd = (
        [sys.executable, str(isolated_script), str(coord_file), *coord_args]
        if args.isolated
        else [sys.executable, "-m", "dsv4_vllm.v1.engine.coordinator", *coord_args]
    )

    api_file = root / "dsv4_vllm" / "entrypoints" / "openai" / "api_server.py"
    api_args = [
        "--model", str(args.model),
        "--ipc-dir", str(ipc_dir),
        "--served-model-name", args.served_model_name,
        "--host", args.host,
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--default-temperature", str(args.default_temperature),
    ]
    frontend_cmd = (
        [sys.executable, str(isolated_script), str(api_file), *api_args]
        if args.isolated
        else [sys.executable, "-m", "dsv4_vllm.entrypoints.openai.api_server", *api_args]
    )

    backend_proc = subprocess.Popen(backend_cmd, env=env, start_new_session=True)
    frontend_env = env.copy()
    frontend_env["CUDA_VISIBLE_DEVICES"] = ""
    frontend_preexec = None
    if args.numa_affinity and hasattr(os, "sched_setaffinity"):
        from dsv4_vllm.distributed.numa import numa_node_cpulist
        numa0_cpus = numa_node_cpulist(0)
        if numa0_cpus:
            def _pin_numa0(cpus=set(numa0_cpus)):
                try:
                    os.sched_setaffinity(0, cpus)
                except OSError:
                    pass
            frontend_preexec = _pin_numa0
    frontend_proc = subprocess.Popen(frontend_cmd, env=frontend_env, preexec_fn=frontend_preexec)

    stopping = False

    def _terminate(_signum=None, _frame=None):
        nonlocal stopping
        if stopping:
            return
        stopping = True
        if frontend_proc.poll() is None:
            frontend_proc.terminate()
        if backend_proc.poll() is None:
            try:
                os.killpg(backend_proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)

    try:
        while True:
            b_rc = backend_proc.poll()
            f_rc = frontend_proc.poll()
            if b_rc is not None or f_rc is not None:
                _terminate()
                break
            time.sleep(0.5)
    finally:
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if proc is backend_proc:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        proc.kill()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main(build_parser().parse_args())
