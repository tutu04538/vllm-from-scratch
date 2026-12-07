"""Time fixed-shape eager-prepared decode with and without sequence parallel."""

import argparse
import json
import os
import statistics
import time
from contextlib import contextmanager
from datetime import timedelta
from math import ceil
from pathlib import Path

import torch
import torch.distributed as dist

from minivllm.config import ModelConfig
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.parallel import LayerParallel
from minivllm.worker.gpu.dsv4_runner import DeepseekV4Runner

BATCHES = (1, 56, 128)
CONTEXTS = (384, 4096)
PAGES_PER_REQUEST = ceil((max(CONTEXTS) + 1) / 64)


@contextmanager
def capture_collectives(tp_group):
    """Log the inputs to each recorded collective without changing replay."""
    calls = []
    originals = {
        name: getattr(dist, name)
        for name in ("all_reduce", "all_gather_single", "reduce_scatter_single")
    }

    def wrap(name, fn):
        def invoke(*args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                t = args[0] if name == "all_reduce" else args[1]
                scope = "tp" if kwargs.get("group") == tp_group else "ep"
                calls.append(
                    dict(
                        collective=name.removesuffix("_single"),
                        group=scope,
                        dtype=str(t.dtype),
                        shape=list(t.shape),
                        input_bytes=t.nbytes,
                        output_bytes=args[0].nbytes,
                    )
                )
            return fn(*args, **kwargs)

        return invoke

    try:
        for name, fn in originals.items():
            setattr(dist, name, wrap(name, fn))
        yield calls
    finally:
        for name, fn in originals.items():
            setattr(dist, name, fn)


def token(owner, pos, replica):
    return 100 + (owner * 3571 + pos * 37 + replica * 16127) % 50000


def prefill(runner, start, end, replica):
    for owner in range(1, max(BATCHES) + 1):
        for j in range(start, end, 256):
            positions = range(j, min(j + 256, end))
            ids = [token(owner, p, replica) for p in positions]
            runner.step(
                ids,
                positions,
                [owner] * len(ids),
                rows=len(ids),
                decode=False,
                sample_rows=[],
            )


def stage(runner, n, context, replica):
    owners = list(range(1, n + 1))
    ids = [token(owner, context, replica) for owner in owners]

    def step():
        return runner.step(ids, [context] * n, owners, rows=n, decode=True)

    sampled, selected = step()
    assert selected["bucket"] == n and selected["fallback"] is None, selected
    return step, sampled.tolist()


def timing(runner, n, step, repeats):
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    measured = {"graph_cuda_ms": [], "runner_wall_ms": []}
    for _ in range(3):
        dist.barrier()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
        events[0].record()
        for i in range(repeats):
            runner.graphs[n].replay()
            events[i + 1].record()
        events[-1].synchronize()
        measured["graph_cuda_ms"].append(
            [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        )

        dist.barrier()
        wall = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            step()
            torch.cuda.synchronize()
            wall.append((time.perf_counter() - t0) * 1000)
        measured["runner_wall_ms"].append(wall)
    return measured


@torch.inference_mode()
def main(args):
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    runner = p = None
    try:
        p = LayerParallel.eight_gpu(sequence_parallel=args.sequence_parallel)
        config = ModelConfig(
            model=str(args.model),
            max_model_len=9216,
            hf_config=json.loads((args.model / "config.json").read_text()),
        )
        model = get_model(
            config, device, layer_parallel=p, num_blocks=args.blocks, max_requests=128
        )
        runner = DeepseekV4Runner(model, capture_sizes=BATCHES)
        runner.capture((128, 1))
        with capture_collectives(p.group) as calls:
            runner.capture((56,))
        if rank == 0:
            (args.output / "collectives.json").write_text(json.dumps(calls, indent=2))
        for owner in range(1, max(BATCHES) + 1):
            start = 1 + (owner - 1) * PAGES_PER_REQUEST
            runner.table[owner, :PAGES_PER_REQUEST] = torch.arange(
                start, start + PAGES_PER_REQUEST, device=device, dtype=torch.int32
            )
        last = 0
        results = []
        for context in CONTEXTS:
            if rank == 0:
                print(
                    f"prefill {last}..{context - 1} for 128 requests per DP", flush=True
                )
            # The prior timed graph already wrote the position at last for
            # all 128 owners, using the exact same token as the source history.
            prefill(runner, last + bool(last), context, p.replica)
            torch.cuda.synchronize()
            for n in BATCHES:
                step, sampled = stage(runner, n, context, p.replica)
                measured = timing(runner, n, step, args.repeats)
                results.append(
                    dict(batch_per_dp=n, context=context, sampled=sampled, **measured)
                )
                if rank == 0:
                    wall = [x for trial in measured["runner_wall_ms"] for x in trial]
                    print(
                        f"ctx {context} batch {n} median {statistics.median(wall):.3f} ms",
                        flush=True,
                    )
                if n == 56 and rank == 0:
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ]
                    ) as prof:
                        step()
                        torch.cuda.synchronize()
                    prof.export_chrome_trace(
                        str(args.output / f"decode-{context}.json")
                    )
                elif n == 56:
                    step()
                    torch.cuda.synchronize()
            last = context
        doc = dict(
            sequence_parallel=p.sequence_parallel,
            blocks=args.blocks,
            rank=rank,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            cases=results,
        )
        (args.output / f"rank-{rank}.json").write_text(json.dumps(doc, indent=2))
        dist.barrier()
        if rank == 0:
            print("VERIFIED", flush=True)
    finally:
        if runner is not None:
            runner.close()
        if p is not None:
            dist.destroy_process_group(p.group)
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--sequence-parallel",
        action=argparse.BooleanOptionalAction,
        help="shard token rows within each TP group (enabled by default)",
    )
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--blocks", type=int, default=10600)
    args = parser.parse_args()
    if args.blocks <= max(BATCHES) * PAGES_PER_REQUEST or args.repeats < 3:
        parser.error("insufficient physical pages or timing repeats")
    args.output.mkdir(parents=True, exist_ok=True)
    main(args)
