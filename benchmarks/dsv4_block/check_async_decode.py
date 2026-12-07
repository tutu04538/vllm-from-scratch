"""Compare every greedy token of synchronous and pipelined eight-GPU runs."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

from minivllm.config import ModelConfig
from minivllm.engine.deepseek_v4 import DeepseekV4Engine
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.parallel import LayerParallel
from minivllm.worker.gpu.dsv4_memory import memory_snapshot, size_runner


def exercise(runner, replica, cases, stop_token, **schedule_options):
    blocks = runner.model.layout.blocks
    engine = DeepseekV4Engine(runner, blocks, token_budget=512, **schedule_options)
    outputs, reasons = defaultdict(list), {}
    cancelled = []
    try:
        for i, (prompt, _) in enumerate(cases):
            if i % 2 == replica:
                engine.submit(str(i), prompt, max_tokens=8 + 5 * (i % 13), ignore_eos=True)
        if replica == 0:
            engine.submit("replace", cases[0][0], max_tokens=95, ignore_eos=True)
        for tick in range(180):
            if tick == 24 and replica == 0:
                assert engine.cancel("replace")
                cancelled = outputs.pop("replace", [])
            if tick == 25 and replica == 0:
                engine.submit("replace", cases[4][0], max_tokens=55, ignore_eos=True)
            if tick == 28 and replica == 1:
                engine.submit("late", cases[5][0], max_tokens=100, ignore_eos=True)
                if stop_token is not None:
                    engine.submit("stop", cases[5][0], max_tokens=16, stop_token_ids=[stop_token])
            events, step = engine.step()
            for event in events:
                key = event["request_id"]
                assert key not in reasons
                outputs[key].extend(event["token_ids"])
                if event["finish_reason"]:
                    reasons[key] = event["finish_reason"]
            if step["done"]:
                break
        else:
            raise AssertionError("failed to drain the service")
        assert set(reasons) == set(outputs)
        assert engine.kv.num_free_blocks() == blocks - 1
        assert all(pool.used == 0 for pool in runner.cache_tables.pools)
        return dict(tokens=dict(outputs), reasons=reasons, cancelled=cancelled,
                    overlapped_steps=engine.overlapped_steps)
    finally:
        engine.close()


@torch.inference_mode()
def main(args):
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    initial = memory_snapshot(device)
    dist.init_process_group("nccl", device_id=device)
    group = runner = None
    try:
        group = LayerParallel.eight_gpu()
        assert (group.ep_reduce_dtype, group.tp_reduce_dtype) == ("bf16", "bf16")
        config = ModelConfig(model=str(args.model), max_model_len=9216,
                             hf_config=json.loads((args.model / "config.json").read_text()))
        model = get_model(config, device, layer_parallel=group, num_blocks=0, max_requests=128)
        runner, _ = size_runner(model, initial, blocks=10600, prefill_token_budget=512)
        cases = json.loads(args.workload.read_text())[:32]
        # Find the stop ID in this precision mode and identical batch composition.
        # A reserved token keeps the reference request active.
        oracle = exercise(runner, group.replica, cases, 129279, async_scheduling=False)
        stop = oracle["tokens"]["stop"][2] if group.replica == 1 else None
        sync = exercise(runner, group.replica, cases, stop, async_scheduling=False)
        asynchronous = exercise(runner, group.replica, cases, stop)
        assert asynchronous["overlapped_steps"] > 20 and sync["overlapped_steps"] == 0
        result = dict(sync=sync, asynchronous=asynchronous)
        (args.output / f"rank-{rank}.json").write_text(json.dumps(result))
        assert sync["tokens"] == asynchronous["tokens"], f"token mismatch on rank {rank}"
        assert sync["reasons"] == asynchronous["reasons"]
        if group.replica == 1:
            assert sync["reasons"]["stop"] == "stop"
        a, b = sync["cancelled"], asynchronous["cancelled"]
        assert a == b
        dist.barrier()
    finally:
        if runner is not None:
            runner.close()
        if group is not None:
            dist.destroy_process_group(group.group)
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("workload", type=Path)
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
