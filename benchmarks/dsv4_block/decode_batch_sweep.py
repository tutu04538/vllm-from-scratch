"""Factorial A/B of decode CUDA graphs on genuinely prefilled, fixed histories."""

import argparse
import json
import os
import statistics
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from sequence_decode import CONTEXTS, PAGES_PER_REQUEST, prefill, stage
from minivllm.config import ModelConfig
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.decode_options import DecodeOptions
from minivllm.models.deepseek_v4.parallel import LayerParallel
from minivllm.worker.gpu.dsv4_runner import DeepseekV4Runner


BATCHES = (2, 4, 8, 16, 32, 56, 96, 128)
MODES = ("base", "s", "ce", "e", "sc", "c", "se", "sce", "base")


def time_graph(graph, repeats):
    times = []
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    for _ in range(2):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
        dist.barrier()
        events[0].record()
        for event in events[1:]:
            graph.replay()
            event.record()
        events[-1].synchronize()
        times.append([a.elapsed_time(b) for a, b in zip(events, events[1:])])
    return times


@torch.inference_mode()
def main(args):
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=15))
    p = LayerParallel.eight_gpu()
    runner = None
    try:
        config = ModelConfig(model=str(args.model), max_model_len=9216,
                             hf_config=json.loads((args.model / "config.json").read_text()))
        model = get_model(config, device, layer_parallel=p, num_blocks=10600, max_requests=128)
        runner = DeepseekV4Runner(model, capture_sizes=BATCHES, c4_aux_streams=True)
        # The runner owns one permanent side stream. The row limits select the
        # capture path separately for each mode, while KV allocations stay live.
        for owner in range(1, max(BATCHES) + 1):
            start = 1 + (owner - 1) * PAGES_PER_REQUEST
            runner.table[owner, :PAGES_PER_REQUEST] = torch.arange(
                start, start + PAGES_PER_REQUEST, device=device, dtype=torch.int32
            )
        rows = []
        last = 0
        for ctx in CONTEXTS:
            prefill(runner, last + bool(last), ctx, p.replica)
            gold = {}
            modes = MODES if not last else reversed(MODES)
            for i, mode in enumerate(modes):
                runner.close()
                runner.pool = torch.cuda.graph_pool_handle()
                flags = "" if mode == "base" else mode
                runner.decode_options = DecodeOptions(
                    True, True, True, *[128 if k in flags else 1 for k in "sce"]
                )
                runner.capture()
                for n in (BATCHES if i % 2 == 0 else reversed(BATCHES)):
                    _, sampled = stage(runner, n, ctx, p.replica)
                    assert sampled == gold.setdefault(n, sampled), (rank, ctx, n, mode)
                    times = time_graph(runner.graphs[n], args.repeats)
                    rows.append(dict(context=ctx, batch=n, mode=mode, order=i,
                                     sampled=sampled, graph_ms=times))
                (args.output / f"rank-{rank}.json").write_text(json.dumps(rows))
                if not rank:
                    print(ctx, mode, [round(statistics.median(r["graph_ms"][0]), 3)
                                      for r in rows[-len(BATCHES):]], flush=True)
            last = ctx
        dist.barrier()
    finally:
        if runner is not None:
            runner.close()
        dist.destroy_process_group(p.group)
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    main(args)
