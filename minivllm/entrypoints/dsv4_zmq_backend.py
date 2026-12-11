"""ZMQ IPC 8-GPU backend worker for DeepSeek-V4 continuous serving.

Runs under ``torchrun --nproc_per_node=8`` (optionally wrapped by
``benchmarks/dsv4_block/isolated.py`` to guarantee zero upstream ``vllm``
imports). Rank 0 binds two Unix-domain ZMQ IPC sockets:

- ``ipc://<ipc_dir>/req.ipc`` (PULL): receives request commands from the
  independent FastAPI/Uvicorn frontend process.
- ``ipc://<ipc_dir>/res.ipc`` (PUSH): publishes batched per-step token events
  back to the frontend process.

Once all 8 ranks finish loading weights and capturing CUDA graphs, rank 0
atomically writes ``<ipc_dir>/ready.json`` and emits a ``("ready", meta)``
event on ``res.ipc``.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import zmq

from minivllm.config import ModelConfig
from minivllm.engine.deepseek_v4 import (
    DEFAULT_ASYNC_SCHEDULING,
    DEFAULT_FREEZE_GC,
    DeepseekV4Engine,
)
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.decode_options import DecodeOptions
from minivllm.models.deepseek_v4.layout import DEFAULT_PREFILL_TOKEN_BUDGET
from minivllm.models.deepseek_v4.parallel import DEFAULT_REDUCE_DTYPE, LayerParallel
from minivllm.worker.gpu.dsv4_memory import memory_snapshot, size_runner
from minivllm.worker.gpu.dsv4_runner import DEFAULT_C4_AUX_STREAMS, DeepseekV4Runner


class ZmqEndpoint:
    """Rank-0 IPC bridge using ZMQ PULL (requests) and PUSH (responses)."""

    def __init__(self, ipc_dir: Path):
        self.ipc_dir = ipc_dir
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        self.req_path = self.ipc_dir / "req.ipc"
        self.res_path = self.ipc_dir / "res.ipc"
        self.ready_path = self.ipc_dir / "ready.json"
        for sock_path in (self.req_path, self.res_path, self.ready_path):
            if sock_path.exists():
                sock_path.unlink()

        self.ctx = zmq.Context()
        self.req_sock = self.ctx.socket(zmq.PULL)
        self.req_sock.setsockopt(zmq.RCVHWM, 0)
        self.req_sock.setsockopt(zmq.LINGER, 0)
        self.req_sock.bind(f"ipc://{self.req_path}")

        self.res_sock = self.ctx.socket(zmq.PUSH)
        self.res_sock.setsockopt(zmq.SNDHWM, 0)
        self.res_sock.setsockopt(zmq.LINGER, 0)
        self.res_sock.bind(f"ipc://{self.res_path}")

        self.poller = zmq.Poller()
        self.poller.register(self.req_sock, zmq.POLLIN)
        self.stop_requested = False

    def mark_ready(self, metadata: dict) -> None:
        tmp = self.ipc_dir / "ready.json.tmp"
        tmp.write_text(json.dumps(metadata, indent=2))
        tmp.replace(self.ready_path)
        self.publish_raw(("ready", metadata))

    def poll(self, block: bool) -> list[tuple]:
        out: list[tuple] = []
        if block:
            while not self.stop_requested:
                ready = dict(self.poller.poll(timeout=100))
                if self.req_sock in ready:
                    break
            if self.stop_requested:
                out.append(("stop",))
        while True:
            try:
                raw = self.req_sock.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            out.append(pickle.loads(raw))
        return out

    def publish_events(self, events: list[tuple]) -> None:
        if events:
            self.publish_raw(("events", events))

    def publish_raw(self, payload: tuple) -> None:
        self.res_sock.send(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))

    def close(self) -> None:
        try:
            self.req_sock.close(linger=0)
            self.res_sock.close(linger=0)
            self.ctx.term()
        finally:
            for sock_path in (self.req_path, self.res_path, self.ready_path):
                try:
                    if sock_path.exists():
                        sock_path.unlink()
                except OSError:
                    pass


def _pick_replica(active_counts: list[int], serial: int) -> int:
    if active_counts[0] < active_counts[1]:
        return 0
    if active_counts[1] < active_counts[0]:
        return 1
    return serial % 2


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    initial = memory_snapshot(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))

    group = runner = bridge = stats = engine = None
    try:
        group = LayerParallel.eight_gpu(
            sequence_parallel=args.sequence_parallel,
            ep_reduce_dtype=args.ep_reduce_dtype,
            tp_reduce_dtype=args.tp_reduce_dtype,
        )
        hf_config = json.loads((args.model / "config.json").read_text())
        config = ModelConfig(
            model=str(args.model),
            max_model_len=args.max_model_len,
            hf_config=hf_config,
        )
        model = get_model(
            config,
            device,
            layer_parallel=group,
            num_blocks=0,
            max_requests=args.max_requests,
        )
        if args.dspark:
            model.enable_dspark(
                args.model,
                args.dspark_tokens,
                args.dspark_max_batch,
                args.dspark_verifier,
            )
        runner, ledger = size_runner(
            model,
            initial,
            c4_aux_streams=args.c4_aux_streams,
            decode_options=DecodeOptions.from_args(args),
            blocks=args.blocks,
            utilization=args.gpu_memory_utilization,
            budget_gib=args.memory_budget_gib,
            prefill_token_budget=args.prefill_token_budget,
            runner_type=DeepseekV4Runner,
        )
        blocks = model.layout.blocks
        engine = DeepseekV4Engine(
            runner,
            blocks,
            max_requests=args.max_requests,
            token_budget=args.prefill_token_budget,
            reserve_full_isl=args.reserve_full_isl,
            async_scheduling=args.async_scheduling,
            freeze_gc=args.freeze_gc,
        )
        engine.time_draft = args.dspark

        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f"memory-{local}.json").write_text(
                json.dumps(ledger, indent=2)
            )
            if local in (0, 4) and args.log_steps:
                stats = (args.output / f"dp{group.replica}.jsonl").open(
                    "w", buffering=1
                )

        cmd_flag = torch.zeros(1, dtype=torch.int32, device=device)
        owned_control_group = None
        control_group = engine.control_group
        if control_group is None:
            owned_control_group = dist.new_group(backend="gloo")
            control_group = owned_control_group
        dist.barrier()

        if local == 0:
            bridge = ZmqEndpoint(args.ipc_dir)

            def _handle_sig(_signum, _frame):
                bridge.stop_requested = True

            signal.signal(signal.SIGTERM, _handle_sig)
            signal.signal(signal.SIGINT, _handle_sig)
            bridge.mark_ready(
                {
                    "model": str(args.model),
                    "max_model_len": engine.max_len,
                    "vocab_size": int(hf_config["vocab_size"]),
                    "eos_token_id": int(hf_config["eos_token_id"]),
                    "blocks": blocks,
                    "max_requests_per_dp": args.max_requests,
                    "dp_size": 2,
                    "tp_size": 4,
                    "dspark": args.dspark,
                    "dspark_tokens": args.dspark_tokens if args.dspark else 0,
                    "dspark_max_batch": args.dspark_max_batch if args.dspark else 0,
                    "dspark_verifier": args.dspark_verifier if args.dspark else None,
                    "ep_reduce_dtype": group.ep_reduce_dtype,
                    "tp_reduce_dtype": group.tp_reduce_dtype,
                }
            )

        # Rank 0 tracks DP replica ownership & active counts for least-loaded routing.
        r0_owners: dict[str, int] = {}
        r0_active = [0, 0]
        r0_serial = 0

        # Every rank tracks only its own replica's active request IDs for cancel.
        local_active: set[str] = set()
        tick = 0
        stop = False
        idle = True

        while True:
            if local == 0:
                raw_cmds = bridge.poll(block=idle and not stop)
                polled: list[tuple] = []
                for cmd in raw_cmds:
                    kind = cmd[0]
                    if kind == "stop":
                        polled.append(("stop",))
                    elif kind == "add":
                        _, key, token_ids, max_tokens, sampling_kwargs = cmd
                        replica = _pick_replica(r0_active, r0_serial)
                        r0_serial += 1
                        r0_owners[key] = replica
                        r0_active[replica] += 1
                        polled.append(
                            ("add", key, replica, token_ids, max_tokens, sampling_kwargs)
                        )
                    elif kind == "cancel":
                        _, key = cmd
                        replica = r0_owners.pop(key, None)
                        if replica is not None:
                            r0_active[replica] = max(0, r0_active[replica] - 1)
                            polled.append(("cancel", key, replica))
            else:
                polled = None

            if engine.draft is not None and not idle:
                cmd_flag[0] = int(bool(polled)) if local == 0 else 0
                dist.broadcast(cmd_flag, src=0)
                if cmd_flag.item():
                    commands = [polled if local == 0 else None]
                    dist.broadcast_object_list(
                        commands, src=0, group=control_group
                    )
                else:
                    commands = [[]]
            else:
                commands = [polled if local == 0 else None]
                dist.broadcast_object_list(commands, src=0, group=control_group)

            had_add = False
            for cmd in commands[0]:
                kind = cmd[0]
                if kind == "stop":
                    stop = True
                elif kind == "add":
                    _, key, replica, token_ids, max_tokens, sampling_kwargs = cmd
                    had_add = True
                    if replica == group.replica:
                        local_active.add(key)
                        engine.submit(
                            key,
                            token_ids,
                            max_tokens=max_tokens,
                            **sampling_kwargs,
                        )
                elif kind == "cancel":
                    _, key, replica = cmd
                    if replica == group.replica:
                        local_active.discard(key)
                        if key in engine.scheduler.requests:
                            engine.cancel(key)

            if idle and not had_add:
                if stop:
                    break
                continue

            t0 = time.perf_counter()
            events, rec = engine.step()
            idle = rec["done"]

            for e in events:
                if e["finish_reason"]:
                    local_active.discard(e["request_id"])

            if stats and not idle:
                log = {k: v for k, v in rec.items() if k not in ("owners", "done")}
                log.update(
                    tick=tick,
                    t=time.perf_counter(),
                    step_s=time.perf_counter() - t0,
                    preemptions=engine.scheduler.num_preemptions,
                    emitted=sum(len(e["token_ids"]) for e in events),
                    finished=[e["request_id"] for e in events if e["finish_reason"]],
                )
                stats.write(json.dumps(log) + "\n")

            if not idle:
                if local == 4:
                    sent = [
                        (e["request_id"], e["token_ids"], e["finish_reason"])
                        for e in events
                    ]
                    dist.send_object_list([sent], dst=0, group=control_group)
                elif local == 0:
                    sent = [
                        (e["request_id"], e["token_ids"], e["finish_reason"])
                        for e in events
                    ]
                    peer = [None]
                    dist.recv_object_list(peer, src=4, group=control_group)
                    merged = sent + peer[0]
                    for req_id, _toks, reason in merged:
                        if reason:
                            rep = r0_owners.pop(req_id, None)
                            if rep is not None:
                                r0_active[rep] = max(0, r0_active[rep] - 1)
                    bridge.publish_events(merged)
                tick += 1

            if stop and idle:
                break

        if args.output is not None:
            (args.output / f"rank-{local}.json").write_text(
                json.dumps(
                    {
                        "rank": local,
                        "peak_allocated": torch.cuda.max_memory_allocated(),
                        "peak_reserved": torch.cuda.max_memory_reserved(),
                        "replays": dict(runner.replays),
                        "eager": dict(runner.eager),
                        "blocks": blocks,
                        "async_scheduling": args.async_scheduling,
                        "dspark": args.dspark,
                        "dspark_verifier": args.dspark_verifier if args.dspark else None,
                        "dspark_tokens": args.dspark_tokens if args.dspark else 0,
                        "dspark_max_batch": args.dspark_max_batch if args.dspark else 0,
                        "overlapped_steps": engine.overlapped_steps,
                        "prefill_token_budget": args.prefill_token_budget,
                        "ep_reduce_dtype": group.ep_reduce_dtype,
                        "tp_reduce_dtype": group.tp_reduce_dtype,
                        "cache_pools": runner.cache_tables.statistics(),
                        "preemptions": engine.scheduler.num_preemptions,
                        "free_after": engine.kv.num_free_blocks(),
                    },
                    indent=2,
                )
            )
        dist.barrier()
    finally:
        if bridge is not None:
            bridge.close()
        if stats is not None:
            stats.close()
        if engine is not None:
            engine.close()
        if owned_control_group is not None:
            dist.destroy_process_group(owned_control_group)
        if runner is not None:
            runner.close()
        if group is not None:
            dist.destroy_process_group(group.group)
        if dist.is_initialized():
            dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="DeepSeek-V4 model directory")
    parser.add_argument("--ipc-dir", type=Path, required=True, help="Directory for ZMQ IPC sockets")
    parser.add_argument("--output", type=Path, default=None, help="Optional stats output directory")
    parser.add_argument("--log-steps", action="store_true", help="Write per-step DP JSONL logs to --output")
    parser.add_argument("--max-model-len", type=int, default=9216)
    parser.add_argument("--max-requests", type=int, default=128)
    parser.add_argument("--dspark", action="store_true", help="Enable DSpark speculative decoding")
    parser.add_argument(
        "--dspark-verifier",
        choices=("serial", "block"),
        default="block",
        help="DSpark verifier mode (default: block)",
    )
    parser.add_argument("--dspark-tokens", type=int, default=3, choices=range(1, 6))
    parser.add_argument(
        "--dspark-max-batch",
        type=int,
        default=16,
        help="Maximum active requests per replica for DSpark drafting",
    )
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


if __name__ == "__main__":
    main(build_parser().parse_args())
