"""Compare a captured TP4/EP8 draft to the checkpoint's standalone DSpark stages."""
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def reference_attention(q, kv, sink, indices, scale):
    # The official TileLang kernel requests 138 KiB of shared memory on SM120.
    batch = torch.arange(len(kv), device=kv.device)[:, None, None]
    selected = kv[batch, indices.long()]
    scores = torch.einsum("bshd,bskd->bshk", q.float(), selected.float()) * scale
    extra = sink[None, None, :, None].expand(*scores.shape[:-1], 1)
    prob = torch.cat([scores, extra], dim=-1).softmax(-1)[..., :-1]
    return torch.einsum("bshk,bskd->bshd", prob.to(kv.dtype), selected)


@torch.inference_mode()
def check(checkpoint, capture):
    sys.path.insert(0, str(checkpoint / "inference"))
    import model as ref  # Official standalone inference/model.py, in this validation process only.

    ref.sparse_attn = reference_attention
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    args = ref.ModelArgs(**json.loads((checkpoint / "inference/config.json").read_text()))
    args.temperature, args.max_batch_size, args.max_seq_len = 0.0, 1, 512
    ref.default_dtype, ref.scale_fmt, ref.scale_dtype = torch.float8_e4m3fn, args.scale_fmt, torch.float8_e8m0fnu
    stages = torch.nn.ModuleList(ref.DSparkBlock(args.n_layers + i, args) for i in range(args.n_mtp_layers))
    embed = ref.ParallelEmbedding(args.vocab_size, args.dim)
    head = ref.ParallelHead(args.vocab_size, args.dim)
    params = {"mtp." + k: v for k, v in stages.named_parameters()}
    params.update({"embed.weight": embed.weight, "head.weight": head.weight})
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    for key, dst in params.items():
        with safe_open(checkpoint / index[key], framework="pt", device="cpu") as reader:
            data = reader.get_tensor(key).cuda()
        if key.endswith("wo_a.weight"):
            scale_key = key.removesuffix("weight") + "scale"
            with safe_open(checkpoint / index[scale_key], framework="pt", device="cpu") as reader:
                scale = reader.get_tensor(scale_key).cuda().view(torch.float8_e8m0fnu).float()
            data = (data.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float()
                    * scale[:, None, :, None]).reshape_as(dst)
        elif dst.dtype == torch.float4_e2m1fn_x2:
            data = data.view(dst.dtype)
        dst.copy_(data)
    stages[0].embed, stages[-1].head = embed, head
    anchor, pos, actual = json.loads((capture / "oracle-output.json").read_text())
    ids = torch.tensor([anchor])
    features = torch.load(capture / "oracle-input.pt", map_location="cuda")[:pos][None]
    for start, window in ((0, features[:, :-1]), (pos - 1, features[:, -1:])):
        hidden, main = stages[0].forward_embed(window, ids)
        for layer in stages:
            hidden = layer(hidden, start, ids, main)
    result, _, _ = stages[-1].forward_head(hidden, ids)
    expected = result[0, 1:1 + len(actual)].tolist()
    print(json.dumps(dict(position=pos, anchor=anchor, expected=expected, actual=actual)))
    assert expected == actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    check(args.checkpoint, args.capture)
