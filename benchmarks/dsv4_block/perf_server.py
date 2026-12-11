"""Run the 004 workload against the continuous engine on eight GPUs."""

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from stream_service import Streams

from minivllm.config import ModelConfig
from minivllm.engine.deepseek_v4 import (
    DEFAULT_ASYNC_SCHEDULING,
    DEFAULT_FREEZE_GC,
    DeepseekV4Engine,
)
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.layout import DEFAULT_PREFILL_TOKEN_BUDGET
from minivllm.models.deepseek_v4.decode_options import DecodeOptions
from minivllm.models.deepseek_v4.parallel import DEFAULT_REDUCE_DTYPE, LayerParallel
from minivllm.worker.gpu.dsv4_memory import memory_snapshot, size_runner
from minivllm.worker.gpu.dsv4_runner import DEFAULT_C4_AUX_STREAMS, DeepseekV4Runner


class ProfileRunner(DeepseekV4Runner):
    capture_profile = False
    profile_output = None
    profile_tick = 0

    def step(
        self,
        ids,
        positions,
        owners,
        *,
        rows,
        decode,
        allow_graph=True,
        sample_rows=None,
        previous_rows=None,
        sampling_specs=None,
    ):
        options = {
            "rows": rows,
            "decode": decode,
            "allow_graph": allow_graph,
            "sample_rows": sample_rows,
            "previous_rows": previous_rows,
            "sampling_specs": sampling_specs,
        }
        if not (
            self.capture_profile
            and self.profile_output
            and decode
            and allow_graph
            and rows >= 16
        ):
            return super().step(ids, positions, owners, **options)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            sampled, dispatch = super().step(ids, positions, owners, **options)
            torch.cuda.synchronize(self.device)
        assert dispatch["bucket"] in self.graphs and dispatch["fallback"] is None
        prof.export_chrome_trace(str(self.profile_output / "decode-trace.json"))
        (self.profile_output / "profile-step.json").write_text(
            json.dumps({"tick": self.profile_tick, **dispatch})
        )
        self.profile_output = None
        return sampled, dispatch


@torch.inference_mode()
def main(args):
    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    initial = memory_snapshot(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    group = runner = http = stats = engine = None
    try:
        group = LayerParallel.eight_gpu(
            sequence_parallel=args.sequence_parallel,
            ep_reduce_dtype=args.ep_reduce_dtype,
            tp_reduce_dtype=args.tp_reduce_dtype,
        )
        config = ModelConfig(
            model=str(args.model),
            max_model_len=9216,
            hf_config=json.loads((args.model / "config.json").read_text()),
        )
        model = get_model(
            config,
            device,
            layer_parallel=group,
            num_blocks=0,
            max_requests=128,
        )
        if args.dspark:
            model.enable_dspark(args.model, args.dspark_tokens, args.dspark_max_batch, args.dspark_verifier)
        runner, ledger = size_runner(
            model,
            initial,
            c4_aux_streams=args.c4_aux_streams,
            decode_options=DecodeOptions.from_args(args),
            blocks=args.blocks,
            utilization=args.gpu_memory_utilization,
            budget_gib=args.memory_budget_gib,
            prefill_token_budget=args.prefill_token_budget,
            runner_type=ProfileRunner,
        )
        blocks = model.layout.blocks
        runner.profile_output = args.output if local == 0 else None
        engine = DeepseekV4Engine(
            runner,
            blocks,
            token_budget=args.prefill_token_budget,
            reserve_full_isl=args.reserve_full_isl,
            async_scheduling=args.async_scheduling,
            freeze_gc=args.freeze_gc,
        )
        engine.time_draft = args.dspark
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"memory-{local}.json").write_text(json.dumps(ledger, indent=2))
        if local in (0, 4):
            stats = (args.output / f"dp{group.replica}.jsonl").open("w", buffering=1)
        cmd_flag = torch.zeros(1, dtype=torch.int32, device=device)
        if local == 0:
            http = Streams(args.port)
            http.start()
        owners = {}
        serial = tick = 0
        stop = False
        idle = True
        last_run = ""
        while True:
            if engine.draft is not None and not idle:
                polled = http.poll(False) if local == 0 else None
                cmd_flag[0] = int(bool(polled)) if local == 0 else 0
                dist.broadcast(cmd_flag, src=0)
                if cmd_flag.item():
                    commands = [polled if local == 0 else None]
                    dist.broadcast_object_list(commands, src=0, group=engine.control_group)
                else:
                    commands = [[]]
            else:
                commands = [http.poll(idle) if local == 0 else None]
                dist.broadcast_object_list(commands, src=0, group=engine.control_group)
            for cmd in commands[0]:
                if cmd[0] == "stop":
                    stop = True
                elif cmd[0] == "add":
                    _, key, ids, limit = cmd
                    replica = serial % 2
                    serial += 1
                    owners[key] = replica
                    last_run = key.partition("/")[0]
                    if replica == group.replica:
                        engine.submit(key, ids, max_tokens=limit, ignore_eos=True)
                elif cmd[0] == "closed":
                    key = cmd[1]
                    if (
                        owners.pop(key, None) == group.replica
                        and key in engine.scheduler.requests
                    ):
                        engine.cancel(key)
            if not owners:
                if stop:
                    break
                idle = True
                continue
            t0 = time.perf_counter()
            runner.capture_profile = last_run == "profile"
            runner.profile_tick = tick
            events, rec = engine.step()
            idle = rec["done"]
            if stats and not idle:
                log = {k: v for k, v in rec.items() if k not in ("owners", "done")}
                log.update(
                    tick=tick,
                    run=last_run,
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
                    dist.send_object_list([sent], dst=0, group=engine.control_group)
                elif local == 0:
                    sent = [
                        (e["request_id"], e["token_ids"], e["finish_reason"])
                        for e in events
                    ]
                    peer = [None]
                    dist.recv_object_list(peer, src=4, group=engine.control_group)
                    http.publish(sent + peer[0])
                tick += 1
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
                    "single_row_decode": {
                        name: getattr(runner.decode_options, name)
                        for name in ("parallel_shared_experts", "fuse_c4_page_indices", "group_ep_all_gather")
                    },
                    "decode_max_rows": {
                        name: getattr(runner.decode_options, name)
                        for name in ("shared_max_rows", "c4_max_rows", "ep_gather_max_rows")
                    },
                    "ep_reduce_dtype": group.ep_reduce_dtype,
                    "tp_reduce_dtype": group.tp_reduce_dtype,
                    "cache_pools": runner.cache_tables.statistics(),
                    "preemptions": engine.scheduler.num_preemptions,
                    "free_after": engine.kv.num_free_blocks(),
                }
            )
        )
        dist.barrier()
    finally:
        if http:
            http.close()
        if stats:
            stats.close()
        if engine:
            engine.close()
        if runner:
            runner.close()
        if group:
            dist.destroy_process_group(group.group)
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dspark-verifier", choices=("serial", "block"), default="serial",
                        help="serial preserves ordinary decode row shapes; block verifies all candidates together")
    parser.add_argument("--dspark", action="store_true", help="enable fixed-length greedy DSpark verification")
    parser.add_argument("--dspark-tokens", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--dspark-max-batch", type=int, default=1, help="maximum requests per replica for drafting")
    DecodeOptions.add_arguments(parser)
    parser.add_argument(
        "--freeze-gc", action=argparse.BooleanOptionalAction, default=DEFAULT_FREEZE_GC,
        help="freeze the initialized worker heap during serving (default: %(default)s)",
    )
    parser.add_argument(
        "--c4-aux-streams", action=argparse.BooleanOptionalAction, default=DEFAULT_C4_AUX_STREAMS,
        help="overlap C4 projections and compression up to 1024 rows (default: %(default)s)",
    )
    parser.add_argument(
        "--async-scheduling",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ASYNC_SCHEDULING,
        help="overlap pure decode scheduling with the preceding GPU replay (default: %(default)s)",
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--sequence-parallel",
        action=argparse.BooleanOptionalAction,
        help="shard token rows within each TP group (enabled by default)",
    )
    parser.add_argument(
        "--ep-reduce-dtype",
        choices=("fp32", "bf16"),
        default=DEFAULT_REDUCE_DTYPE,
        help="dtype for the routed-expert reduction (default: %(default)s)",
    )
    parser.add_argument(
        "--tp-reduce-dtype",
        choices=("fp32", "bf16"),
        default=DEFAULT_REDUCE_DTYPE,
        help="dtype for the tensor-parallel reduction (default: %(default)s)",
    )
    parser.add_argument("--port", type=int, default=38441)
    parser.add_argument(
        "--blocks", type=int, help="explicit 64-token page count, including null page"
    )
    parser.add_argument(
        "--prefill-token-budget",
        type=int,
        default=DEFAULT_PREFILL_TOKEN_BUDGET,
        help="scheduled tokens per step per replica, including decode (default: %(default)s)",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.94)
    parser.add_argument(
        "--memory-budget-gib",
        type=float,
        help="optional limit on process GPU memory above initial device use",
    )
    parser.add_argument(
        "--reserve-full-isl", action=argparse.BooleanOptionalAction, default=True
    )
    main(parser.parse_args())
