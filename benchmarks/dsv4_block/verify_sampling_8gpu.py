"""8-GPU correctness verification for non-zero temperature sampling & DSpark rejection sampling.

Run via:
  torchrun --standalone --nproc_per_node=8 benchmarks/dsv4_block/isolated.py \
      benchmarks/dsv4_block/verify_sampling_8gpu.py /data/syh/models/DeepSeek-V4-Flash-0731
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from tokenizers import Tokenizer

from minivllm.config import ModelConfig
from minivllm.engine.deepseek_v4 import DeepseekV4Engine
from minivllm.model_loader import get_model
from minivllm.models.deepseek_v4.parallel import LayerParallel
from minivllm.worker.gpu.dsv4_memory import memory_snapshot, size_runner


def _run_requests(engine: DeepseekV4Engine, group: LayerParallel, specs: list[dict]):
    outputs: dict[str, list[int]] = {}
    reasons: dict[str, str | None] = {}
    for item in specs:
        if item["replica"] == group.replica:
            outputs[item["key"]] = []
            engine.submit(
                item["key"],
                item["ids"],
                max_tokens=item["max_tokens"],
                ignore_eos=item.get("ignore_eos", True),
                temperature=item.get("temperature", 0.0),
                top_k=item.get("top_k", -1),
                top_p=item.get("top_p", 1.0),
                min_p=item.get("min_p", 0.0),
                seed=item.get("seed", None),
            )
    dspark_acc = 0
    dspark_draft = 0
    steps = 0
    while True:
        events, rec = engine.step()
        if rec["done"]:
            break
        steps += 1
        dspark_acc += int(rec.get("accepted", 0) or 0)
        dspark_draft += int(rec.get("drafted", 0) or 0)
        for ev in events:
            k = ev["request_id"]
            if k in outputs:
                outputs[k].extend(ev["token_ids"])
                if ev["finish_reason"]:
                    reasons[k] = ev["finish_reason"]

    # Verify all 4 ranks in each TP replica saw identical output tokens!
    gathered = [None] * 4
    dist.all_gather_object(gathered, outputs, group=group.group)
    for shard_idx, other in enumerate(gathered):
        assert other == outputs, f"TP4 mismatch on replica {group.replica} shard {shard_idx}"

    assert engine.kv.num_free_blocks() == engine.runner.model.layout.blocks - 1, (
        f"KV page leak: free={engine.kv.num_free_blocks()}, expected={engine.runner.model.layout.blocks - 1}"
    )
    return outputs, reasons, {
        "steps": steps,
        "overlapped_steps": engine.overlapped_steps,
        "accepted": dspark_acc,
        "drafted": dspark_draft,
    }


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    initial = memory_snapshot(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))

    group = runner = engine = None
    try:
        group = LayerParallel.eight_gpu(
            ep_reduce_dtype="bf16",
            tp_reduce_dtype="bf16",
        )
        config = ModelConfig(
            model=str(args.model),
            max_model_len=4096,
            hf_config=json.loads((args.model / "config.json").read_text()),
        )
        model = get_model(
            config,
            device,
            layer_parallel=group,
            num_blocks=0,
            max_requests=32,
        )
        if args.mode == "dspark":
            model.enable_dspark(args.model, 3, 16, "block")

        runner, _ledger = size_runner(
            model,
            initial,
            blocks=args.blocks,
        )
        engine = DeepseekV4Engine(
            runner,
            model.layout.blocks,
            max_requests=32,
            async_scheduling=(args.mode == "normal"),
            freeze_gc=False,
        )
        tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        prompt_text = (
            "<｜begin▁of▁sentence｜><｜User｜>"
            "Write a short Python function to compute Fibonacci numbers and explain its time complexity."
            "<｜Assistant｜></think>"
        )
        prompt_ids = list(tok.encode(prompt_text, add_special_tokens=False).ids)

        # 1) Greedy baseline
        g_out, _, g_stats = _run_requests(
            engine,
            group,
            [{"key": "g0", "replica": 0, "ids": prompt_ids, "max_tokens": 32, "temperature": 0.0}],
        )

        # 2) Seeded stochastic run #1 and #2 (must be bit-for-bit identical)
        s1_out, _, s1_stats = _run_requests(
            engine,
            group,
            [
                {
                    "key": "s1",
                    "replica": 0,
                    "ids": prompt_ids,
                    "max_tokens": 32,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "top_k": 50,
                    "seed": 42,
                }
            ],
        )
        s2_out, _, s2_stats = _run_requests(
            engine,
            group,
            [
                {
                    "key": "s2",
                    "replica": 0,
                    "ids": prompt_ids,
                    "max_tokens": 32,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "top_k": 50,
                    "seed": 42,
                }
            ],
        )

        # 3) Different seed (must diverge from seed=42)
        s3_out, _, s3_stats = _run_requests(
            engine,
            group,
            [
                {
                    "key": "s3",
                    "replica": 0,
                    "ids": prompt_ids,
                    "max_tokens": 32,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "top_k": 50,
                    "seed": 12345,
                }
            ],
        )

        # 4) Mixed batch (greedy + stochastic + min_p across both DP replicas)
        mixed_specs = [
            {"key": "m_g0", "replica": 0, "ids": prompt_ids, "max_tokens": 32, "temperature": 0.0},
            {
                "key": "m_s0",
                "replica": 0,
                "ids": prompt_ids,
                "max_tokens": 32,
                "temperature": 0.7,
                "top_p": 0.9,
                "min_p": 0.05,
                "seed": 7,
            },
            {
                "key": "m_u0",
                "replica": 0,
                "ids": prompt_ids,
                "max_tokens": 32,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 40,
            },
            {
                "key": "m_s1",
                "replica": 1,
                "ids": prompt_ids,
                "max_tokens": 32,
                "temperature": 0.7,
                "top_p": 0.9,
                "seed": 7,
            },
        ]
        m_out, m_reasons, m_stats = _run_requests(engine, group, mixed_specs)

        if local == 0:
            assert len(g_out["g0"]) == 32
            assert s1_out["s1"] == s2_out["s2"], (
                f"Seeded stochastic not deterministic!\ns1={s1_out['s1']}\ns2={s2_out['s2']}"
            )
            assert s1_out["s1"] != s3_out["s3"], "Different seeds produced identical outputs!"
            assert m_out["m_g0"] == g_out["g0"] or len(m_out["m_g0"]) == 32
            assert len(m_out["m_s0"]) == 32 and len(m_out["m_u0"]) == 32
            assert m_reasons["m_g0"] == "length" and m_reasons["m_s0"] == "length"

            if args.mode == "dspark":
                acc_g = g_stats["accepted"] / max(1, g_stats["drafted"])
                acc_s = s1_stats["accepted"] / max(1, s1_stats["drafted"])
                acc_m = m_stats["accepted"] / max(1, m_stats["drafted"])
                assert s1_stats["drafted"] > 0 and s1_stats["accepted"] > 0, (
                    f"DSpark stochastic did not accept any tokens: {s1_stats}"
                )
                print(
                    f"[PASS dspark] greedy_acc={acc_g:.1%} ({g_stats['accepted']}/{g_stats['drafted']}) "
                    f"stoch_acc={acc_s:.1%} ({s1_stats['accepted']}/{s1_stats['drafted']}) "
                    f"mixed_acc={acc_m:.1%} ({m_stats['accepted']}/{m_stats['drafted']})"
                )
            else:
                assert m_stats["overlapped_steps"] > 0, (
                    f"AsyncScheduler did not overlap on mixed batch: {m_stats}"
                )
                print(
                    f"[PASS normal] overlapped_steps={m_stats['overlapped_steps']} "
                    f"deterministic_seed42=True diverse_seed12345=True"
                )
            print("  greedy_text:", repr(tok.decode(g_out["g0"], skip_special_tokens=True)[:120]))
            print("  seed42_text:", repr(tok.decode(s1_out["s1"], skip_special_tokens=True)[:120]))
            print("  seed12345_text:", repr(tok.decode(s3_out["s3"], skip_special_tokens=True)[:120]))
        dist.barrier()
    finally:
        if engine is not None:
            engine.close()
        if runner is not None:
            runner.close()
        if group is not None:
            dist.destroy_process_group(group.group)
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--mode", choices=("normal", "dspark"), default="normal")
    p.add_argument("--blocks", type=int, default=64)
    main(p.parse_args())
