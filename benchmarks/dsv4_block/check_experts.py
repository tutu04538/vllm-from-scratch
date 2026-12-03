"""Independent FP4 nibble/scale and fixed-routing checks on real expert weights."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from minivllm.models.deepseek_v4.block import DeepSeekV4Block


def unpack(data, scale):
    codes = data.view(torch.uint8)
    nibbles = torch.stack((codes & 15, codes >> 4), -1).flatten(1)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=data.device)
    values = levels[(nibbles & 7).long()] * torch.where(nibbles < 8, 1, -1)
    return (
        (values.unflatten(1, (-1, 32)) * scale.float().unsqueeze(-1))
        .flatten(1)
        .bfloat16()
    )


@torch.inference_mode()
def check(model, layer):
    b = DeepSeekV4Block(model, layer)
    mapping = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def get(k):
        with safe_open(model / mapping[k], framework="pt") as f:
            return f.get_tensor(k).cuda()

    from minivllm.models.deepseek_v4.kernels import experts

    checked_values = 0
    weights = {}
    samples = []
    for e in (0, 3, 7, 31, 125, 255):
        group = []
        for proj in ("w1", "w3", "w2"):
            stem = f"layers.{layer}.ffn.experts.{e}.{proj}"
            raw, sc = get(stem + ".weight"), get(stem + ".scale")
            matrix = unpack(raw, sc)
            # Check both nibbles, across a scale boundary and the last element.
            for n, k in (
                (0, 0),
                (1, 1),
                (7, 31),
                (7, 32),
                (matrix.size(0) - 1, matrix.size(1) - 1),
            ):
                byte = int(raw[n, k // 2]) & 255
                nibble = (byte >> (4 * (k % 2))) & 15
                value = (
                    (0, 0.5, 1, 1.5, 2, 3, 4, 6)[nibble % 8]
                    * (-1 if nibble >= 8 else 1)
                    * float(sc[n, k // 32].float())
                )
                assert float(matrix[n, k]) == value
                samples.append(
                    {
                        "expert": e,
                        "projection": proj,
                        "n": n,
                        "k": k,
                        "byte": byte,
                        "decoded": value,
                    }
                )
            group.append(matrix)
        weights[e] = group
        for packed, scales, expected in (
            (b.packed[0], b.packed[2], torch.cat(group[:2])),
            (b.packed[1], b.packed[3], group[2]),
        ):
            n, k = expected.shape
            columns = [0, 1, 31, 32, k - 1]
            probe = torch.zeros(len(columns), k, dtype=torch.bfloat16, device="cuda")
            probe[torch.arange(len(columns)), columns] = 1
            ids = torch.zeros((len(columns), 1), device=probe.device, dtype=torch.int32)
            gates = torch.ones_like(ids, dtype=torch.float32)
            aligned = experts.align(ids, 1, 8, None)
            actual = experts.gemm(
                probe,
                packed[e : e + 1],
                scales[e : e + 1],
                b.workspace,
                aligned,
                gates,
                8,
                1,
                False,
                n,
            )
            torch.testing.assert_close(actual, expected[:, columns].T, rtol=0, atol=0)
            checked_values += actual.numel()
    gen = torch.Generator(device="cuda").manual_seed(1731)
    x = torch.randn(5, 4096, device="cuda", generator=gen, dtype=torch.bfloat16)
    errors = {}
    for tag, ids in (
        ("one", [[7]]),
        ("shared_dest", [[255]] * 5),
        ("six", [list(weights)] * 5),
    ):
        ids = torch.tensor(ids, device="cuda", dtype=torch.int32)
        gates = torch.rand(ids.shape, device="cuda", generator=gen)
        gates = gates / gates.sum(1, keepdim=True) * b.c["routed_scaling_factor"]
        h = x[: len(ids)]
        out = b.experts(h, gates, ids)
        expected = torch.zeros_like(h, dtype=torch.float32)
        for e, (w1, w3, w2) in weights.items():
            row, slot = torch.where(ids == e)
            if not len(row):
                continue
            gate = F.linear(h[row], w1).float().clamp(max=10)
            up = F.linear(h[row], w3).float().clamp(-10, 10)
            y = F.linear((F.silu(gate) * up).bfloat16(), w2)
            expected[row] += y.float() * gates[row, slot, None]
        d = out.float() - expected
        errors[tag] = {
            "relative_rms": float(d.norm() / expected.norm()),
            "max_abs": float(d.abs().max()),
        }
        assert errors[tag]["relative_rms"] < 0.02, (tag, errors[tag])
    return {
        "samples": samples,
        "errors": errors,
        "checked_repacked_values": checked_values,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("layer", type=int)
    a = p.parse_args()
    result = check(a.model, a.layer)
    a.output.write_text(json.dumps(result, indent=2))
    print(result["errors"])
