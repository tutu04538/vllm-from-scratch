"""Run greedy DeepSeek V4 completions on two TP4 replicas sharing EP8."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from tokenizers import Tokenizer

from .config import ModelConfig
from .engine.deepseek_v4 import (
    DEFAULT_ASYNC_SCHEDULING,
    DEFAULT_FREEZE_GC,
    DeepseekV4Engine,
)
from .model_loader import get_model
from .models.deepseek_v4.layout import DEFAULT_PREFILL_TOKEN_BUDGET
from .models.deepseek_v4.decode_options import DecodeOptions
from .models.deepseek_v4.parallel import DEFAULT_REDUCE_DTYPE, LayerParallel
from .worker.gpu.dsv4_memory import memory_snapshot, size_runner
from .worker.gpu.dsv4_runner import DEFAULT_C4_AUX_STREAMS


@torch.inference_mode()
def generate(args):
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    initial = memory_snapshot(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    parallel = runner = engine = None
    try:
        parallel = LayerParallel.eight_gpu(
            sequence_parallel=args.sequence_parallel,
            ep_reduce_dtype=args.ep_reduce_dtype,
            tp_reduce_dtype=args.tp_reduce_dtype,
        )
        tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        prompts = [tokenizer.encode(s).ids for s in args.prompt]
        if args.max_tokens < 1 or any(not ids or len(ids) >= 9216 for ids in prompts):
            raise ValueError(
                "supply 1..9215 prompt tokens and a positive output budget"
            )
        config = ModelConfig(
            model=str(args.model),
            max_model_len=9216,
            hf_config=json.loads((args.model / "config.json").read_text()),
        )
        model = get_model(
            config, device, layer_parallel=parallel, num_blocks=0, max_requests=128
        )
        if args.dspark:
            model.enable_dspark(args.model, args.dspark_tokens, args.dspark_max_batch, args.dspark_verifier)
        runner, _ = size_runner(
            model,
            initial,
            c4_aux_streams=args.c4_aux_streams,
            decode_options=DecodeOptions.from_args(args),
            blocks=args.blocks,
            utilization=args.gpu_memory_utilization,
            budget_gib=args.memory_budget_gib,
            prefill_token_budget=args.prefill_token_budget,
            capture=not args.eager,
        )
        engine = DeepseekV4Engine(
            runner,
            model.layout.blocks,
            token_budget=args.prefill_token_budget,
            async_scheduling=args.async_scheduling,
            freeze_gc=args.freeze_gc,
        )
        for i, ids in enumerate(prompts):
            if i % 2 == parallel.replica:
                engine.submit(
                    str(i),
                    ids,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    min_p=args.min_p,
                    seed=args.seed,
                )
        generated = {}
        while True:
            events, info = engine.step(allow_graph=not args.eager)
            if info["done"]:
                break
            gathered = [None] * parallel.world
            dist.all_gather_object(
                gathered, events if parallel.shard == 0 else [], group=engine.control_group
            )
            if parallel.rank != 0:
                continue
            # One writer keeps interleaved token streams valid JSON Lines.
            for replica_events in gathered:
                for event in replica_events:
                    key = event["request_id"]
                    history = generated.setdefault(key, [])
                    history.extend(event["token_ids"])
                    if event["finish_reason"]:
                        event["text"] = tokenizer.decode(history)
                        event["completion_tokens"] = len(history)
                    print(json.dumps(event, ensure_ascii=False), flush=True)
        dist.barrier()
    finally:
        if engine is not None:
            engine.close()
        if runner is not None:
            runner.close()
        if parallel is not None:
            dist.destroy_process_group(parallel.group)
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
    parser.add_argument("model", type=Path)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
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
    parser.add_argument("--memory-budget-gib", type=float)
    parser.add_argument(
        "--eager", action="store_true", help="disable decode graph capture and replay"
    )
    generate(parser.parse_args())
