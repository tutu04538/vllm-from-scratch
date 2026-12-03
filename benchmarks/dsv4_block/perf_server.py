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
from minivllm.engine.deepseek_v4 import DeepseekV4Engine
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.parallel import LayerParallel
from minivllm.worker.gpu.dsv4_runner import DeepseekV4Runner


class ProfileRunner(DeepseekV4Runner):
    capture_profile = False
    profile_output = None
    profile_tick = 0

    def step(self, ids, positions, owners, *, rows, decode, allow_graph=True):
        options = {"rows": rows, "decode": decode, "allow_graph": allow_graph}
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
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    group = runner = http = stats = None
    try:
        group = LayerParallel.eight_gpu()
        config = ModelConfig(
            model=str(args.model),
            max_model_len=9216,
            hf_config=json.loads((args.model / "config.json").read_text()),
        )
        model = get_model(
            config,
            device,
            layer_parallel=group,
            num_blocks=args.blocks,
            max_requests=128,
        )
        runner = ProfileRunner(model)
        runner.profile_output = args.output if local == 0 else None
        runner.capture()
        engine = DeepseekV4Engine(
            runner, args.blocks, reserve_full_isl=args.reserve_full_isl
        )
        args.output.mkdir(parents=True, exist_ok=True)
        if local in (0, 4):
            stats = (args.output / f"dp{group.replica}.jsonl").open("w", buffering=1)
        if local == 0:
            http = Streams(args.port)
            http.start()
        owners = {}
        serial = tick = 0
        stop = False
        idle = True
        last_run = ""
        while True:
            commands = [http.poll(idle) if local == 0 else None]
            dist.broadcast_object_list(commands, src=0)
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
                sent = (
                    [
                        (e["request_id"], e["token_ids"], e["finish_reason"])
                        for e in events
                    ]
                    if group.shard == 0
                    else []
                )
                gathered = [None] * 8
                dist.all_gather_object(gathered, sent)
                if http:
                    http.publish(gathered[0] + gathered[4])
                tick += 1
        (args.output / f"rank-{local}.json").write_text(
            json.dumps(
                {
                    "rank": local,
                    "peak_allocated": torch.cuda.max_memory_allocated(),
                    "peak_reserved": torch.cuda.max_memory_reserved(),
                    "replays": dict(runner.replays),
                    "eager": dict(runner.eager),
                    "blocks": args.blocks,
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
        if runner:
            runner.close()
        if group:
            dist.destroy_process_group(group.group)
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=38441)
    parser.add_argument("--blocks", type=int, default=150)
    parser.add_argument(
        "--reserve-full-isl", action=argparse.BooleanOptionalAction, default=True
    )
    main(parser.parse_args())
