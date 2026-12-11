"""Launch DeepSeek-V4 OpenAI FastAPI frontend + 8-GPU ZMQ IPC backend together.

Spawns two decoupled process trees:
1. ``torchrun --nproc_per_node=8`` running ``dsv4_zmq_backend.py`` (optionally
   via ``benchmarks/dsv4_block/isolated.py`` to guarantee zero ``vllm`` imports).
2. Independent ``uvicorn`` FastAPI process running ``dsv4_openai_frontend.py``
   connected solely through Unix-domain ZMQ IPC sockets under ``--ipc-dir``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from minivllm.engine.deepseek_v4 import DEFAULT_ASYNC_SCHEDULING, DEFAULT_FREEZE_GC
from minivllm.models.deepseek_v4.decode_options import DecodeOptions
from minivllm.models.deepseek_v4.layout import DEFAULT_PREFILL_TOKEN_BUDGET
from minivllm.models.deepseek_v4.parallel import DEFAULT_REDUCE_DTYPE
from minivllm.worker.gpu.dsv4_runner import DEFAULT_C4_AUX_STREAMS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="DeepSeek-V4 model directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="dsv4")
    parser.add_argument("--master-port", type=int, default=29611)
    parser.add_argument("--ipc-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--log-steps", action="store_true")
    parser.add_argument("--log-level", default="warning")
    parser.add_argument(
        "--isolate-upstream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Wrap backend and frontend with benchmarks/dsv4_block/isolated.py",
    )
    parser.add_argument("--max-model-len", type=int, default=9216)
    parser.add_argument("--max-requests", type=int, default=128)
    parser.add_argument("--default-max-tokens", type=int, default=1024)
    parser.add_argument("--default-temperature", type=float, default=1.0)
    parser.add_argument("--dspark", action="store_true")
    parser.add_argument("--dspark-verifier", choices=("serial", "block"), default="block")
    parser.add_argument("--dspark-tokens", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--dspark-max-batch", type=int, default=16)
    DecodeOptions.add_arguments(parser)
    parser.add_argument(
        "--freeze-gc",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_FREEZE_GC,
    )
    parser.add_argument(
        "--c4-aux-streams",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_C4_AUX_STREAMS,
    )
    parser.add_argument(
        "--async-scheduling",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ASYNC_SCHEDULING,
    )
    parser.add_argument(
        "--sequence-parallel",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--ep-reduce-dtype",
        choices=("fp32", "bf16"),
        default=DEFAULT_REDUCE_DTYPE,
    )
    parser.add_argument(
        "--tp-reduce-dtype",
        choices=("fp32", "bf16"),
        default=DEFAULT_REDUCE_DTYPE,
    )
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.94)
    parser.add_argument("--memory-budget-gib", type=float)
    parser.add_argument(
        "--prefill-token-budget",
        type=int,
        default=DEFAULT_PREFILL_TOKEN_BUDGET,
    )
    parser.add_argument(
        "--reserve-full-isl",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    backend_script = repo_root / "minivllm" / "entrypoints" / "dsv4_zmq_backend.py"
    frontend_script = repo_root / "minivllm" / "entrypoints" / "dsv4_openai_frontend.py"
    isolated_script = repo_root / "benchmarks" / "dsv4_block" / "isolated.py"

    owns_ipc = args.ipc_dir is None
    ipc_dir = (
        Path(tempfile.mkdtemp(prefix=f"dsv4-ipc-{args.port}-"))
        if owns_ipc
        else args.ipc_dir
    )
    ipc_dir.mkdir(parents=True, exist_ok=True)

    backend_args = [
        str(args.model),
        "--ipc-dir",
        str(ipc_dir),
        "--max-model-len",
        str(args.max_model_len),
        "--max-requests",
        str(args.max_requests),
        "--dspark-verifier",
        args.dspark_verifier,
        "--dspark-tokens",
        str(args.dspark_tokens),
        "--dspark-max-batch",
        str(args.dspark_max_batch),
        "--ep-reduce-dtype",
        args.ep_reduce_dtype,
        "--tp-reduce-dtype",
        args.tp_reduce_dtype,
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--prefill-token-budget",
        str(args.prefill_token_budget),
        "--freeze-gc" if args.freeze_gc else "--no-freeze-gc",
        "--c4-aux-streams" if args.c4_aux_streams else "--no-c4-aux-streams",
        "--async-scheduling" if args.async_scheduling else "--no-async-scheduling",
        "--sequence-parallel" if args.sequence_parallel else "--no-sequence-parallel",
        "--reserve-full-isl" if args.reserve_full_isl else "--no-reserve-full-isl",
    ]
    if args.dspark:
        backend_args.append("--dspark")
    if args.output is not None:
        backend_args.extend(["--output", str(args.output)])
    if args.log_steps:
        backend_args.append("--log-steps")
    if args.blocks is not None:
        backend_args.extend(["--blocks", str(args.blocks)])
    if args.memory_budget_gib is not None:
        backend_args.extend(["--memory-budget-gib", str(args.memory_budget_gib)])

    for flag, attr in (
        ("parallel-shared-experts", "parallel_shared_experts"),
        ("fuse-c4-page-indices", "fuse_c4_page_indices"),
        ("group-ep-all-gather", "group_ep_all_gather"),
    ):
        val = getattr(args, attr, None)
        if val is not None:
            backend_args.append(f"--{flag}" if val else f"--no-{flag}")
    for flag, attr in (
        ("shared-max-rows", "shared_max_rows"),
        ("c4-max-rows", "c4_max_rows"),
        ("ep-gather-max-rows", "ep_gather_max_rows"),
    ):
        val = getattr(args, attr, None)
        if val is not None:
            backend_args.extend([f"--{flag}", str(val)])

    torchrun_bin = shutil.which("torchrun")
    if torchrun_bin:
        backend_cmd = [
            torchrun_bin,
            "--standalone",
            "--nproc_per_node=8",
            "--master-port",
            str(args.master_port),
        ]
    else:
        backend_cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=8",
            "--master-port",
            str(args.master_port),
        ]
    if args.isolate_upstream and isolated_script.exists():
        backend_cmd.append(str(isolated_script))
    backend_cmd.append(str(backend_script))
    backend_cmd.extend(backend_args)

    frontend_cmd = [sys.executable]
    if args.isolate_upstream and isolated_script.exists():
        frontend_cmd.append(str(isolated_script))
    frontend_cmd.extend(
        [
            str(frontend_script),
            str(args.model),
            "--ipc-dir",
            str(ipc_dir),
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--served-model-name",
            args.served_model_name,
            "--max-model-len",
            str(args.max_model_len),
            "--default-max-tokens",
            str(args.default_max_tokens),
            "--default-temperature",
            str(args.default_temperature),
            "--log-level",
            args.log_level,
        ]
    )

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    pythonpath = env.get("PYTHONPATH", "")
    if str(repo_root) not in pythonpath.split(os.pathsep):
        env["PYTHONPATH"] = (
            f"{repo_root}{os.pathsep}{pythonpath}" if pythonpath else str(repo_root)
        )

    frontend_env = env.copy()
    frontend_env["CUDA_VISIBLE_DEVICES"] = ""

    backend_proc = subprocess.Popen(backend_cmd, env=env)
    frontend_proc = subprocess.Popen(frontend_cmd, env=frontend_env)

    stopping = False

    def _shutdown(_signum, _frame):
        nonlocal stopping
        if stopping:
            return
        stopping = True
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    exit_code = 0
    try:
        while True:
            b_rc = backend_proc.poll()
            f_rc = frontend_proc.poll()
            if b_rc is not None or f_rc is not None:
                if b_rc is not None and b_rc != 0:
                    exit_code = b_rc
                elif f_rc is not None and f_rc != 0:
                    exit_code = f_rc
                break
            time.sleep(0.2)
    finally:
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
        deadline = time.monotonic() + 15.0
        for proc in (frontend_proc, backend_proc):
            remaining = max(0.5, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if owns_ipc:
            shutil.rmtree(ipc_dir, ignore_errors=True)

    sys.exit(exit_code)


if __name__ == "__main__":
    main(build_parser().parse_args())
