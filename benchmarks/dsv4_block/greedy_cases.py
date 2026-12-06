"""Compare the production sharded argmax with the recorded greedy outputs."""

import json

import torch

from minivllm.worker.gpu.dsv4_runner import DeepseekV4Runner


def verify_compact_greedy(args, model):
    runner = DeepseekV4Runner(model, capture_sizes=(1,))
    try:
        runner.capture()
        runner.table[1, :8] = torch.arange(1, 9, device=model.device, dtype=torch.int32)
        observed = {}
        for name in ("paris", "count", "long"):
            ref = json.loads((args.oracle / f"{name}.json").read_text())
            prompt = ref["prompt"]
            steps = []
            for start in range(0, len(prompt), 128):
                part = prompt[start : start + 128]
                last_chunk = start + len(part) == len(prompt)
                sampled, _ = runner.step(
                    part,
                    range(start, start + len(part)),
                    [1] * len(part),
                    rows=len(part),
                    decode=False,
                    sample_rows=[len(part) - 1] if last_chunk else [],
                )
                if last_chunk:
                    steps.append(int(sampled[-1]))
            for offset, token in enumerate(ref["tokens"][:-1]):
                sampled, _ = runner.step(
                    [token], [len(prompt) + offset], [1], rows=1, decode=True
                )
                steps.append(int(sampled[0]))
            assert steps == ref["tokens"], (name, steps, ref["tokens"])
            observed[name] = steps
        return observed
    finally:
        runner.close()
