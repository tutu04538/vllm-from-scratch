"""Measure N=64 vs N=128 in graph replay on one 32-expert shard of EP8."""
import argparse
import statistics
from pathlib import Path
from unittest.mock import patch

import torch

from dsv4_vllm.config.model import ModelConfig
from dsv4_vllm.distributed.parallel_state import init_single_gpu_parallel
from dsv4_vllm.kernels.fp8 import activate
from dsv4_vllm.kernels.sm120_fp4_ops import sm120_fp4_ops
from dsv4_vllm.model_executor.layers.fused_moe import FusedMoEConfig, FusedMoEParallelConfig
from dsv4_vllm.model_executor.layers.fused_moe.experts.sm120_fp4 import Sm120Mxfp4W4A8Experts
from dsv4_vllm.model_executor.models.deepseek_v4.weight_loader import load_layer_weights


@torch.inference_mode()
def main(args):
    init_single_gpu_parallel()
    device = torch.device("cuda", 0)
    mc = ModelConfig(model=str(args.model), max_model_len=4096)
    cfg = FusedMoEConfig(
        256, 32, 0, 6, 4096, 2048, mc.swiglu_limit,
        mc.routed_scaling_factor, "sm120_fp4", FusedMoEParallelConfig(4, 2, 8, 0, True)
    )
    exp = Sm120Mxfp4W4A8Experts(cfg, device)
    t, _, _ = load_layer_weights(args.model, 3, 256, device)
    exp.load_local_experts(*(
        [t[f"ffn.experts.{e}.{w}.{kind}"] for e in range(32)]
        for kind in ("weight", "scale") for w in ("w1", "w3", "w2")
    ))
    del t
    ops = sm120_fp4_ops()
    gemm = ops.w4a8_moe_k256
    torch.manual_seed(args.seed)

    def capture(inp, tile):
        def force_tile(*a):
            assert a[12] == 16 and a[13] in (64, 128)
            return gemm(*a[:13], tile, *a[14:])

        with patch.object(ops, "w4a8_moe_k256", force_tile):
            exp.apply_fp8(*inp)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = exp.apply_fp8(*inp)
        graph.replay()
        return graph, out

    for m in (1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 128, 192, 256, 320, 384, 512, 768, 1024):
        times = {64: [], 128: []}
        for i in range(8):
            x = torch.randn((m, 4096), dtype=torch.bfloat16, device=device) * 0.1
            val, ids = torch.randn((m, 256), device=device).topk(6)
            inp = (*activate(x), val.softmax(1), ids.int())
            graphs = {n: capture(inp, n) for n in times}
            rms = (graphs[64][1].float() - graphs[128][1].float()).square().mean().sqrt()
            assert rms.item() < 0.001
            for n in ((64, 128) if i%2 else (128, 64)):
                graph = graphs[n][0]
                for _ in range(10):
                    graph.replay()
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(100):
                    graph.replay()
                end.record()
                end.synchronize()
                times[n].append(start.elapsed_time(end) * 10)
        print(m, *(round(statistics.median(v), 2) for v in times.values()),
              sum(a < b for a, b in zip(*times.values())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/data/syh/models/DeepSeek-V4-Flash-0731"))
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
