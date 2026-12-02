"""Layer-local loading and kernel layouts for the official DeepSeek-V4 FP8/MXFP4 checkpoint."""

import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    deepgemm_post_process_fp8_weight_block,
    per_token_group_quant_fp8_packed_for_deepgemm,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_moe_mxfp4_layer_for_marlin,
)
from vllm.utils.deep_gemm import fp8_gemm_nt


class LayerWeights:
    def __init__(self, model, layer, device):
        model = Path(model)
        self.config = json.loads((model / "config.json").read_text())
        if not 0 <= layer < self.config["num_hidden_layers"]:
            raise ValueError(f"invalid layer {layer}")
        index = json.loads((model / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        prefix = f"layers.{layer}."
        files = defaultdict(list)
        for name, shard in index.items():
            if name.startswith(prefix):
                files[shard].append(name)
        if not files:
            raise ValueError(f"no weights for {prefix}")
        self.tensors = {}
        self.manifest = {}
        for shard, names in files.items():
            with safe_open(model / shard, framework="pt") as reader:
                for name in names:
                    short = name[len(prefix) :]
                    value = reader.get_tensor(name)
                    self.tensors[short] = value.to(device)
                    self.manifest[name] = {
                        "local": short,
                        "shard": shard,
                        "dtype": str(value.dtype),
                        "shape": list(value.shape),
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
            self.fp8[name] = deepgemm_post_process_fp8_weight_block(
                self[name + ".weight"], self[name + ".scale"], (128, 128), True
            )
        weight, scales = self.fp8[name]
        activations = per_token_group_quant_fp8_packed_for_deepgemm(x.contiguous(), 128)
        out = x.new_empty((x.shape[0], weight.shape[0]))
        fp8_gemm_nt(activations, (weight, scales), out, is_deep_gemm_e8m0_used=True)
        return out

    def pack_experts(self):
        def stacked(suffix):
            return torch.stack(
                [
                    self[f"ffn.experts.{i}.{suffix}"].view(torch.uint8)
                    for i in range(self.config["n_routed_experts"])
                ]
            )

        def gate_up(suffix):
            return torch.cat([stacked("w1." + suffix), stacked("w3." + suffix)], dim=1)

        packed = prepare_moe_mxfp4_layer_for_marlin(
            SimpleNamespace(params_dtype=torch.bfloat16),
            gate_up("weight"),
            stacked("w2.weight"),
            gate_up("scale"),
            stacked("w2.scale"),
            None,
            None,
        )
        for k in list(self.tensors):
            if k.startswith("ffn.experts."):
                _, _, expert, projection, kind = k.split(".")
                self.manifest[self.prefix + k].update(
                    target=("marlin_w2" if projection == "w2" else "marlin_w13")
                    + "_"
                    + kind,
                    expert=int(expert),
                    projection=projection,
                )
                del self.tensors[k]
        return packed[:4]
