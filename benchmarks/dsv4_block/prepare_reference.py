"""Build a vLLM oracle containing original blocks 0, 2 and 3, in that order."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

LAYERS = (0, 2, 3)


def prepare(model, output):
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((model / "config.json").read_text())
    config.update(
        num_hidden_layers=3,
        num_hash_layers=2,
        compress_ratios=[config["compress_ratios"][i] for i in LAYERS],
        num_nextn_predict_layers=0,
    )
    (output / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        target = output / name
        if not target.exists():
            target.symlink_to((model / name).resolve())
    source = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shards = defaultdict(dict)
    for key, shard in source.items():
        parts = key.split(".")
        if parts[0] == "layers" and int(parts[1]) in LAYERS:
            parts[1] = str(LAYERS.index(int(parts[1])))
        elif parts[0] not in (
            "embed",
            "head",
            "norm",
            "hc_head_scale",
            "hc_head_base",
            "hc_head_fn",
        ):
            continue
        shards[shard][key] = ".".join(parts)
    mapping = {}
    for i, (original, keys) in enumerate(shards.items()):
        name = f"slice-{i:03d}.safetensors"
        with safe_open(model / original, framework="pt") as handle:
            save_file(
                {dst: handle.get_tensor(src) for src, dst in keys.items()},
                output / name,
            )
        mapping.update(dict.fromkeys(keys.values(), name))
    (output / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.model, args.output)
