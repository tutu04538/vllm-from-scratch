"""Check the selected mHC backend through the three-layer model forward."""

import argparse
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open

from minivllm.models.deepseek_v4 import paged
from minivllm.models.deepseek_v4.block import DeepSeekV4Block
from minivllm.models.deepseek_v4.kernels import mhc, mhc_backend, mhc_triton
from minivllm.models.deepseek_v4.kernels.mhc_tiles import hc_head_fuse_tilelang
from minivllm.models.deepseek_v4.model import DeepseekV4ForCausalLM


@torch.inference_mode()
def main(path, expected_backend):
    implementations = {
        "tilelang": {
            "pre": mhc.mhc_pre_tilelang,
            "bridge": mhc.mhc_fused_post_pre_tilelang,
            "post": mhc.mhc_post_tilelang,
            "head": hc_head_fuse_tilelang,
        },
        "triton": {
            "pre": mhc_triton.pre,
            "bridge": mhc_triton.bridge,
            "post": mhc_triton.post,
            "head": mhc_triton.head,
        },
    }
    assert mhc_backend.BACKEND_NAME == expected_backend
    for name, operation in implementations[expected_backend].items():
        assert getattr(mhc_backend, name) is operation, name

    torch.cuda.set_device(0)
    torch.manual_seed(765)
    cfg = json.loads((path / "config.json").read_text())
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def weight(name):
        with safe_open(path / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).cuda().contiguous()

    model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
    model.parallel = SimpleNamespace(shard=0, sum_tp=lambda x: x)
    model.embed = (torch.randn((16, 4096), device="cuda") * 0.2).bfloat16()
    model.norm = weight("norm.weight")
    model.hc = [weight(name) for name in ("hc_head_fn", "hc_head_scale", "hc_head_base")]
    model.config = cfg
    model.blocks = []
    names = (
        "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm.weight",
        "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm.weight",
    )
    for layer in range(3):
        block = DeepSeekV4Block.__new__(DeepSeekV4Block)
        block.w = {name: weight(f"layers.{layer}.{name}") for name in names}
        block.c = cfg
        block.attn = None
        block.route = MethodType(lambda self, x, ids: (None, None), block)
        block.shared_partial = MethodType(lambda self, x: x * 0.015625, block)
        model.blocks.append(block)
    model.caches = [None] * len(model.blocks)
    model.fixed_experts = MethodType(lambda self, block, x, w, ids: x * 0.03125, model)
    batch = SimpleNamespace(ids=torch.tensor([1, 2], device="cuda", dtype=torch.int64))
    other = "tilelang" if expected_backend == "triton" else "triton"

    with patch.object(paged, "paged_attention", lambda attn, x, batch, cache: x * 0.0625):
        actual = model.forward(batch)
        with patch.multiple(mhc_backend, **implementations[other]):
            reference = model.forward(batch)

    if expected_backend == "tilelang":
        reference, actual = actual, reference
    delta = reference.float() - actual.float()
    relative_rms = (delta.norm() / reference.float().norm().clamp_min(1e-20)).item()
    max_abs = delta.abs().max().item()
    assert torch.isfinite(actual).all() and relative_rms < 0.05 and max_abs < 0.5
    print(f"selected {expected_backend}, three-layer rel_rms {relative_rms}, max_abs {max_abs}")
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-backend", choices=("triton", "tilelang"), default="triton")
    parser.add_argument("--model", type=Path, default="/data/syh/models/DeepSeek-V4-Flash-0731")
    args = parser.parse_args()
    main(args.model, args.expected_backend)
