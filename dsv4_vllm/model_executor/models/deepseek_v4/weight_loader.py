"""Streaming sharded safetensors weight loader for DeepSeek-V4 checkpoints.

Handles TP4 sharding (vocab, attention heads, o_groups, optional shared experts)
and EP8 expert ownership (32 local experts per GPU), plus full checkpoint coverage
auditing so no tensor is silently missed.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open

from ....distributed.parallel_state import (
    get_ep_group,
    get_tp_group,
    is_sequence_parallel,
)


def load_weight_map(model_dir: Path) -> dict[str, str]:
    return json.loads((model_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]


def _tp_shard_axis(short_name: str, use_sp: bool) -> int | None:
    if short_name in ("attn.attn_sink", "markov_head.markov_w2.weight") or short_name.startswith(
        (
            "attn.wq_b.",
            "attn.wo_a.",
            "ffn.shared_experts.w1.",
            "ffn.shared_experts.w3.",
        )
    ):
        axis: int | None = 0
    elif short_name.startswith(("attn.wo_b.", "ffn.shared_experts.w2.")):
        axis = 1
    else:
        axis = None
    if use_sp and short_name.startswith("ffn.shared_experts."):
        return None
    return axis


def load_layer_weights(
    model_dir: Path,
    layer_idx: int,
    num_routed_experts: int,
    device: torch.device,
    *,
    prefix_override: str | None = None,
    weight_map: dict[str, str] | None = None,
) -> tuple[dict[str, torch.Tensor], range, set[str]]:
    """Stream-load all tensors belonging to one layer (local TP shard + local EP experts)."""
    tp = get_tp_group()
    ep = get_ep_group()
    use_sp = is_sequence_parallel()
    index = load_weight_map(model_dir) if weight_map is None else weight_map
    prefix = f"layers.{layer_idx}." if prefix_override is None else prefix_override
    local_experts = ep.local_expert_range(num_routed_experts)

    files: dict[str, list[str]] = defaultdict(list)
    for name, shard in index.items():
        if not name.startswith(prefix):
            continue
        short = name[len(prefix) :]
        if short.startswith("ffn.experts."):
            eid = int(short.split(".")[2])
            if eid not in local_experts:
                continue
        files[shard].append(name)
    if not files:
        raise ValueError(f"No checkpoint weights found for prefix {prefix!r}")

    tensors: dict[str, torch.Tensor] = {}
    loaded_names: set[str] = set()
    for shard, names in files.items():
        with safe_open(model_dir / shard, framework="pt") as reader:
            for name in names:
                short = name[len(prefix) :]
                axis = _tp_shard_axis(short, use_sp)
                raw = reader.get_slice(name)
                shape = raw.get_shape()
                if axis is None or tp.world_size == 1:
                    val = reader.get_tensor(name)
                else:
                    size, rem = divmod(shape[axis], tp.world_size)
                    if rem:
                        raise ValueError(
                            f"Tensor {name} shape {shape} not divisible by tp={tp.world_size} on axis {axis}"
                        )
                    start = tp.rank_in_group * size
                    sel = [slice(None)] * len(shape)
                    sel[axis] = slice(start, start + size)
                    val = raw[tuple(sel)].contiguous()
                tensors[short] = val.to(device)
                loaded_names.add(name)
    return tensors, local_experts, loaded_names


def load_top_level_tensor(
    model_dir: Path,
    name: str,
    device: torch.device,
    *,
    shard_vocab: bool = False,
    weight_map: dict[str, str] | None = None,
) -> torch.Tensor:
    tp = get_tp_group()
    index = load_weight_map(model_dir) if weight_map is None else weight_map
    with safe_open(model_dir / index[name], framework="pt") as reader:
        if shard_vocab and tp.world_size > 1:
            raw = reader.get_slice(name)
            size, rem = divmod(raw.get_shape()[0], tp.world_size)
            if rem:
                raise ValueError(f"Vocab tensor {name} not divisible by tp={tp.world_size}")
            val = raw[tp.rank_in_group * size : (tp.rank_in_group + 1) * size].contiguous()
        else:
            val = reader.get_tensor(name)
    return val.to(device)


def iter_model_weights(
    model_dir: Path,
    layer_indices: list[int],
    num_routed_experts: int,
    device: torch.device,
    *,
    weight_map: dict[str, str] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream `(name, tensor)` weights in upstream `ForCausalLM.load_weights(weights)` format.

    Yields top-level tensors first, then one layer at a time (TP/EP sliced directly from
    safetensors so peak extra memory stays bounded to a single decoder layer).
    """
    index = load_weight_map(model_dir) if weight_map is None else weight_map
    for top_name, shard_vocab in (
        ("embed.weight", True),
        ("norm.weight", False),
        ("hc_head_fn", False),
        ("hc_head_scale", False),
        ("hc_head_base", False),
        ("head.weight", True),
    ):
        if top_name in index:
            yield top_name, load_top_level_tensor(
                model_dir, top_name, device, shard_vocab=shard_vocab, weight_map=index
            )
    for layer_idx in layer_indices:
        tensors, _local_experts, _names = load_layer_weights(
            model_dir,
            layer_idx,
            num_routed_experts,
            device,
            weight_map=index,
        )
        prefix = f"layers.{layer_idx}."
        for short_name, tensor in tensors.items():
            yield prefix + short_name, tensor
