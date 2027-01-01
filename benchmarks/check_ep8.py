"""TP4 x DP2 x EP8 crossover checks with real layer-3 weights and synthetic routing.
Use --check-repeats 20 to check bitwise repeatability. EP4 is supported for
correctness smoke tests only, with --nproc-per-node=4 --ep-size 4.
Run with python -m torch.distributed.run --standalone --nproc-per-node=8 benchmarks/check_ep8.py
"""
import argparse
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from dsv4_vllm.config.model import ModelConfig
from dsv4_vllm.distributed import parallel_state as ps
from dsv4_vllm.distributed.numa import bind_rank_to_gpu_numa
from dsv4_vllm.kernels.fp8 import activate
from dsv4_vllm.model_executor.layers.fused_moe import FusedMoEConfig, FusedMoEParallelConfig
from dsv4_vllm.model_executor.layers.fused_moe.layer import FusedMoE
from dsv4_vllm.model_executor.models.deepseek_v4.weight_loader import load_layer_weights


def compare(calls, rounds, iters, device):
    """Median of the slowest rank, interleaved rounds, includes host sync stalls."""
    times = {key: [] for key in calls}
    for fn in calls.values():
        for _ in range(4):
            fn()
    for i in range(rounds):
        keys = list(calls)
        for key in keys[i % len(keys):] + keys[:i % len(keys)]:
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(iters):
                calls[key]()
            torch.cuda.synchronize()
            us = (time.perf_counter() - start) * 1e6 / iters
            val = torch.tensor(us, device=device)
            dist.all_reduce(val, op=dist.ReduceOp.MAX)
            times[key].append(val.item())
    return {name: round(statistics.median(samples), 1) for name, samples in times.items()}


@torch.inference_mode()
def main(args):
    rank = int(os.environ["LOCAL_RANK"])
    bind_rank_to_gpu_numa(rank)
    device = torch.device("cuda", rank)
    ps.init_distributed_environment(local_rank=rank, timeout_minutes=3)
    ep = args.ep_size
    assert dist.get_world_size() == ep
    tp = ep // 2
    local = 256 // ep
    ps.initialize_model_parallel(tp, 2)
    mc = ModelConfig(model=str(args.model), max_model_len=4096)
    k = mc.num_experts_per_tok
    assert (k, mc.n_routed_experts, mc.moe_intermediate_size) == (6, 256, 2048)
    cfg = FusedMoEConfig(
        256, local, rank * local, k, 4096, 2048, mc.swiglu_limit,
        mc.routed_scaling_factor, "sm120_fp4", FusedMoEParallelConfig(tp, 2, ep, rank, True)
    )
    layer = FusedMoE(cfg, device)
    expert = layer.experts
    tensors, ids, _ = load_layer_weights(args.model, 3, 256, device)
    expert.load_local_experts(*(
        [tensors[f"ffn.experts.{e}.{w}.{kind}"] for e in ids]
        for kind in ("weight", "scale") for w in ("w1", "w3", "w2")
    ))
    del tensors
    default = expert._should_use_prefill_deepgemm

    def run_case(m, hot, asymmetric, single_dest=False):
        torch.manual_seed(args.seed + 31 * rank + m)
        assert m >= ep and m % ep == 0
        rows = m // ep
        live = rows if not asymmetric or rank < tp else min(rows, 2)
        x = torch.randn((rows, 4096), dtype=torch.bfloat16, device=device) * 0.1
        scores = torch.randn((rows, 256), device=device)
        if hot:
            scores.view(rows, ep, local)[:, :, :8] += 5
        if single_dest:
            # Rank 0 receives all work but sends none. All other ranks have
            # zero incoming routes and must still return the peer results.
            scores[:, local:] = -torch.inf
        val, ids = scores.topk(k)
        ids = ids.int()
        weights = val.softmax(1)
        if single_dest and rank == 0:
            ids.fill_(-1)
            weights.zero_()
        weights[live:] = 0
        ids[live:] = -1
        x[live:] = 0
        inputs = {}
        for a2a in (False, True):
            n = live if a2a else rows
            inputs[a2a] = (x[:n], weights[:n], ids[:n], activate(x[:n]))

        def call(a2a, mode):
            expert._should_use_prefill_deepgemm = default if mode is None else (
                lambda *a, **kw: mode
            )
            xx, w, ii, fp = inputs[a2a]
            return layer(xx, w, ii, fp8_input=fp, enable_fp8_comm=True, force_prefill_a2a=a2a)

        variants = {"ag": (False, None), "a2a": (True, None)}
        if not asymmetric:
            variants.update(sm=(True, False), dg=(True, True))
            if not hot:
                variants.update(ag16=(False, False), ag128=(False, True))
        calls = {key: (lambda a=a, d=d: call(a, d)) for key, (a, d) in variants.items()}
        ref = calls["ag"]()[:live].float()
        err = torch.stack([
            (fn()[:live].float() - ref).square().mean().sqrt() for fn in calls.values()
        ]).max()
        dist.all_reduce(err, op=dist.ReduceOp.MAX)
        assert torch.isfinite(err) and err < 0.001, (m, err)
        if args.check_repeats:
            for key, fn in calls.items():
                first = fn()[:live].clone()
                changed = torch.zeros((), dtype=torch.int32, device=device)
                for _ in range(args.check_repeats):
                    current = fn()[:live]
                    changed += (current.view(torch.int16) != first.view(torch.int16)).any()
                dist.all_reduce(changed, op=dist.ReduceOp.MAX)
                assert not changed.item(), (m, key, hot, asymmetric, single_dest, changed.item())
            if not rank:
                print(f"PASS EP{ep} rows={m} hot={hot} asym={asymmetric} single={single_dest} "
                      f"repeats={args.check_repeats} variants={list(calls)}", flush=True)
        if single_dest:
            return
        result = compare(calls, args.rounds, args.iters, device)
        if not rank:
            tag = "asym" if asymmetric else ("hot" if hot else "uniform")
            print(tag, m, result, f"rms={err.item():.2g}", flush=True)

    for hot, asym in [(False, False), (True, False), (False, True)]:
        for m in args.rows:
            run_case(m, hot, asym)
    if args.check_repeats:
        run_case(256, False, False, single_dest=True)
    ps.destroy_distributed_environment()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/data/syh/models/DeepSeek-V4-Flash-0731"))
    parser.add_argument("--ep-size", type=int, choices=(4, 8), default=8)
    parser.add_argument("--check-repeats", type=int, default=0)
    parser.add_argument("--seed", type=int, default=127)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--rows", type=int, nargs="+",
                        default=[512, 768, 1024, 1280, 1536, 1792, 2048, 3072, 4096])
    main(parser.parse_args())
