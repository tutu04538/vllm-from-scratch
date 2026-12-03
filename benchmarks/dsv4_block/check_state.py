"""Exercise append boundaries, padded batches, empty rows and cache reuse."""

import argparse
import json
from pathlib import Path

import torch

from minivllm.models.deepseek_v4.block import DeepSeekV4Block


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def visible(cache):
    data = [cache.swa.data]
    if cache.compressed is not None:
        data.append(cache.compressed.data)
    if cache.index_pages is not None:
        data.append(cache.index_pages)
    data.extend(cache.pool_states.values())
    return data


@torch.inference_mode()
def check(a):
    block = DeepSeekV4Block(a.model, a.layer)
    sample = torch.load(
        a.reference / str(a.layer) / "0009.pt", map_location="cuda:0", weights_only=True
    )
    h, ids, pos = (sample[k] for k in ("hidden", "ids", "positions"))
    results = []
    for boundary in (4, 128, 256):
        n = boundary + 1
        full = block.new_cache()
        expected = block.forward(h[:n], ids[:n], pos[:n], full)
        split = block.new_cache()
        actual = [block.forward(h[: n - 2], ids[: n - 2], pos[: n - 2], split)]
        for i in (n - 2, n - 1):
            actual.append(
                block.forward(h[i : i + 1], ids[i : i + 1], pos[i : i + 1], split)
            )
        row = [
            rel(v, t)
            for v, t in zip(actual, (expected[:-2], expected[-2:-1], expected[-1:]))
        ]
        if not max(row) < 0.05:
            raise AssertionError((boundary, row))
        results.append({"boundary": boundary, "prefix_then_decode_rrms": row})

    # Interleave two owners, with deliberately invalid positions and IDs in padded rows.
    h2 = torch.stack((h[:5], h[9:14]))
    ids2 = torch.stack((ids[:5], ids[9:14]))
    pos2 = pos[:5].repeat(2, 1)
    pos2[1, 3:] = -999
    ids2[1, 3:] = -999
    h2[1, 3:] = torch.nan
    ca, cb = block.new_cache(), block.new_cache()
    out = block.forward_batch(h2, ids2, pos2, [5, 3], [ca, cb])
    single = block.new_cache()
    expected = block.forward(h2[1, :3], ids2[1, :3], pos2[1, :3], single)
    assert torch.equal(out[1, :3], expected) and torch.count_nonzero(out[1, 3:]) == 0
    for actual, original in zip(visible(cb), visible(single), strict=True):
        assert torch.equal(actual, original)
    idle = [v.clone() for v in visible(ca)]
    result = block.forward_batch(
        h2[:, :1],
        ids2[:, :1],
        torch.tensor([[-999], [3]], device=h.device),
        [0, 1],
        [ca, cb],
    )
    assert ca.length == 5 and cb.length == 4 and torch.count_nonzero(result[0]) == 0
    assert all(torch.equal(x, y) for x, y in zip(idle, visible(ca), strict=True))
    cb.reset()
    again = block.forward(h2[1, :3], ids2[1, :3], pos2[1, :3], cb)
    assert torch.equal(again, expected) and cb.length == 3
    return {
        "layer": a.layer,
        "boundaries": results,
        "padded_batch": True,
        "idle_owner": True,
        "reused_owner": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("layer", type=int)
    a = p.parse_args()
    result = check(a)
    a.output.write_text(json.dumps(result, indent=2))
    print(result)
