"""Offline DP2 paired-arrivals simulation, measured in prompt tokens, not time."""
import json
import random
import statistics
from pathlib import Path

from dsv4_vllm.v1.engine.coordinator import _pick_replica


def peak_tokens(lengths, paired):
    counts = [0, 0]
    remaining = [0, 0]
    for idx, size in enumerate(lengths):
        pair = (size, lengths[idx+1]) if paired and idx+1 < len(lengths) else None
        rank = _pick_replica(counts, idx, remaining, dspark_max_batch=32, pair_lengths=pair)
        counts[rank] += 1
        remaining[rank] += size
    assert counts[0] == counts[1]
    return max(remaining)


if __name__ == "__main__":
    data = json.loads((Path(__file__).parent / "data/seed42-256.json").read_text())
    workloads = {
        "prompts": [len(row[0]) for row in data],
        "bimodal": [128]*7 + [4096],
        "mixed": [64, 128, 256, 512, 1024, 2048, 4096, 8192],
        "fixed": [512],
    }
    for label, vals in workloads.items():
        for n in (8, 16, 32, 64):
            rng = random.Random(123)
            batches = [rng.choices(vals, k=n) for _ in range(500)]
            print(label, n, *(round(statistics.mean(peak_tokens(batch, paired)
                                                     for batch in batches))
                              for paired in (False, True)))
