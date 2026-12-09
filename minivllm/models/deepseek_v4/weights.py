"""Layer-local loading and kernel layouts for the official DeepSeek-V4 FP8/MXFP4 checkpoint."""

import json
from collections import defaultdict
from pathlib import Path

import deep_gemm
import torch
from safetensors import safe_open

from .kernels import experts
from .kernels.fp8 import activate, weight_layout
from .parallel import LayerParallel


class LayerWeights:
    def __init__(self, model, layer, device, parallel=None, *, draft=False):
        self.parallel = parallel or LayerParallel()
        model = Path(model)
        self.config = json.loads((model / "config.json").read_text())
        layers = self.config["num_hidden_layers"]
        valid_layers = range(layers, len(self.config["compress_ratios"])) if draft else range(layers)
        if layer not in valid_layers:
            raise ValueError(f"invalid layer {layer}")
        index = json.loads((model / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        prefix = f"mtp.{layer - layers}." if draft else f"layers.{layer}."
        files = defaultdict(list)
        self.local_experts = self.parallel.experts(self.config["n_routed_experts"])
        for name, shard in index.items():
            if name.startswith(prefix):
                key = name[len(prefix) :]
                if (
                    key.startswith("ffn.experts.")
                    and int(key.split(".")[2]) not in self.local_experts
                ):
                    continue
                files[shard].append(name)
        if not files:
            raise ValueError(f"no weights for {prefix}")
        self.tensors = {}
        self.manifest = {}
        for shard, names in files.items():
            with safe_open(model / shard, framework="pt") as reader:
                for name in names:
                    short = name[len(prefix) :]
                    axis = None
                    if short in ("attn.attn_sink", "markov_head.markov_w2.weight") or short.startswith(
                        (
                            "attn.wq_b.",
                            "attn.wo_a.",
                            "ffn.shared_experts.w1.",
                            "ffn.shared_experts.w3.",
                        )
                    ):
                        axis = 0
                    if short.startswith(("attn.wo_b.", "ffn.shared_experts.w2.")):
                        axis = 1
                    if self.parallel.sequence_parallel and short.startswith(
                        "ffn.shared_experts."
                    ):
                        axis = None
                    raw = reader.get_slice(name)
                    shape = raw.get_shape()
                    span = None
                    if axis is None or self.parallel.tp == 1:
                        value = reader.get_tensor(name)
                    else:
                        size, rem = divmod(shape[axis], self.parallel.tp)
                        if rem:
                            raise ValueError(f"{name} cannot be sharded evenly")
                        start = self.parallel.shard * size
                        span = [start, start + size]
                        selection = [slice(None)] * len(shape)
                        selection[axis] = slice(*span)
                        value = raw[tuple(selection)].contiguous()
                    self.tensors[short] = value.to(device)
                    self.manifest[name] = {
                        "local": short,
                        "shard": shard,
                        "dtype": str(value.dtype),
                        "shape": shape,
                        "local_shape": list(value.shape),
                        "axis": axis,
                        "span": span,
                    }
        self.prefix = prefix
        self.device = device
        self.fp8 = {}

    def __getitem__(self, name):
        return self.tensors[name]

    def merge(self, merged, left, right):
        for suffix in (".weight", ".scale"):
            first_rows = self.tensors[left + suffix].shape[0]
            for source, offset in ((left, 0), (right, first_rows)):
                self.manifest[self.prefix + source + suffix].update(
                    target=merged + suffix, row_offset=offset
                )
            self.tensors[merged + suffix] = torch.cat(
                (self.tensors.pop(left + suffix), self.tensors.pop(right + suffix))
            )

    def projection(self, name, x):
        if name not in self.fp8:
            self.fp8[name] = weight_layout(
                self[name + ".weight"], self[name + ".scale"]
            )
        weight, scales = self.fp8[name]
        out = x.new_empty((x.shape[0], weight.shape[0]))
        deep_gemm.fp8_gemm_nt(
            activate(x), (weight, scales), out, disable_ue8m0_cast=False
        )
        return out

    def pack_experts(self):
        layers = [[], [], [], []]

        def take(expert, proj, kind):
            key = f"ffn.experts.{expert}.{proj}.{kind}"
            self.manifest[self.prefix + key].update(
                expert=expert,
                local_expert=expert - self.local_experts.start,
                target=("marlin_w2" if proj == "w2" else "marlin_w13") + "_" + kind,
                projection=proj,
            )
            return self.tensors.pop(key)

        for expert in self.local_experts:
            gate_up = torch.cat([take(expert, p, "weight") for p in ("w1", "w3")])
            scales = torch.cat([take(expert, p, "scale") for p in ("w1", "w3")])
            w13, s13 = experts.pack(gate_up, scales)
            w2, s2 = experts.pack(
                take(expert, "w2", "weight"), take(expert, "w2", "scale")
            )
            for items, tensor in zip(layers, (w13, w2, s13, s2)):
                items.append(tensor)
        return tuple(torch.stack(items) for items in layers)
