"""Eight-rank acceptance for full-model decode graphs, eager logits and scheduling."""

import argparse
import gzip
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from minivllm.config import ModelConfig
from minivllm.engine.deepseek_v4 import DEFAULT_ASYNC_SCHEDULING, DEFAULT_FREEZE_GC
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.decode_options import DecodeOptions
from minivllm.models.deepseek_v4.parallel import DEFAULT_REDUCE_DTYPE, LayerParallel
from minivllm.worker.gpu.dsv4_runner import CAPTURE_SIZES, DEFAULT_C4_AUX_STREAMS, DeepseekV4Runner


def error(x, y):
    a, b = x.float(), y.float()
    return {
        "relative_rms": float((a - b).norm() / b.norm().clamp_min(1e-12)),
        "max_abs": float((a - b).abs().max()),
        "mean_abs": float((a - b).abs().mean()),
    }


def write(path, record):
    path.write_text(json.dumps(record, indent=2))


@torch.inference_mode()
def main(args):
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    try:
        p = LayerParallel.eight_gpu(
            sequence_parallel=args.sequence_parallel,
            ep_reduce_dtype=args.ep_reduce_dtype,
            tp_reduce_dtype=args.tp_reduce_dtype,
        )
        t = args.output
        t.mkdir(parents=True, exist_ok=True)
        cfg = ModelConfig(
            model=str(args.model),
            max_model_len=args.max_len,
            hf_config=json.loads((args.model / "config.json").read_text()),
        )
        model = get_model(
            cfg, device, layer_parallel=p, num_blocks=args.blocks, max_requests=128
        )
        with gzip.open(t / f"weights-{rank}.json.gz", "wt") as f:
            json.dump(model.audit, f)
        mem = {
            "loaded": torch.cuda.memory_allocated(),
            "free_after_load": torch.cuda.mem_get_info()[0],
            "peak_load": torch.cuda.max_memory_allocated(),
            "cache_blocks": args.blocks,
        }
        runner = DeepseekV4Runner(
            model, max_tokens=256, full_logits=True, c4_aux_streams=args.c4_aux_streams,
            decode_options=DecodeOptions.from_args(args),
        )
        captured = {}
        for n in reversed(CAPTURE_SIZES):
            start = time.perf_counter()
            runner.capture([n])
            captured[n] = {
                "seconds": time.perf_counter() - start,
                "free": torch.cuda.mem_get_info()[0],
            }
            if rank == 0:
                write(t / "capture.json", captured)
                print("captured", n, captured[n], flush=True)
        from full_cases import verify

        result = verify(args, p, model, runner)
        mem["peak_final"] = torch.cuda.max_memory_allocated()
        write(
            t / f"rank-{rank}.json",
            dict(
                memory=mem,
                replays=dict(runner.replays),
                eager=dict(runner.eager),
                **result,
            ),
        )
        dist.barrier()
        if rank == 0:
            print("VERIFIED", flush=True)
    finally:
        if "runner" in locals():
            runner.close()
        if "p" in locals():
            dist.destroy_process_group(p.group)
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    DecodeOptions.add_arguments(parser)
    parser.add_argument(
        "--freeze-gc", action=argparse.BooleanOptionalAction, default=DEFAULT_FREEZE_GC,
        help="freeze the initialized worker heap during serving (default: %(default)s)",
    )
    parser.add_argument(
        "--c4-aux-streams", action=argparse.BooleanOptionalAction, default=DEFAULT_C4_AUX_STREAMS,
        help="overlap C4 projections and compression up to 1024 rows (default: %(default)s)",
    )
    for name in ("model", "oracle", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--max-len", type=int, default=9216)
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
    parser.add_argument(
        "--async-scheduling",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ASYNC_SCHEDULING,
        help="overlap pure decode scheduling with the preceding GPU replay (default: %(default)s)",
    )
    parser.add_argument("--blocks", type=int, default=150)
    main(parser.parse_args())
