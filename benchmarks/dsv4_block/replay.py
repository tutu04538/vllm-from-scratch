"""Replay captured vLLM block inputs with independent request state."""

import argparse
import json
from pathlib import Path

import torch

from minivllm.models.deepseek_v4.block import DeepSeekV4Block


def difference(actual, target):
    a, b = actual.float(), target.to(actual.device).float()
    d = a - b
    return {
        "max_abs": d.abs().max().item(),
        "mean_abs": d.abs().mean().item(),
        "relative_rms": (d.square().mean() / b.square().mean().clamp_min(1e-20))
        .sqrt()
        .item(),
    }


def compare_cache(cache, trace, ref):
    cache_diff = {}
    for stem, pages in [("swa", cache.swa), ("compressed", cache.compressed)]:
        if pages is None:
            continue
        slots = ref[stem + "_slots"].long()
        local = trace["swa_slots"] if stem == "swa" else trace["compressed_ids"][-1]
        local = local[local >= 0].long()
        raw = pages.data.flatten(1)
        ps = pages.page_size
        page, offset = slots // ps, slots % ps
        payload = raw[:, : ps * 576].view(-1, ps, 576)[page, offset]
        scales = raw[:, ps * 576 :].view(-1, ps, 8)[page, offset, :7]
        actual = torch.cat((payload, scales), -1)
        cache_diff[stem] = {
            "ordered": torch.equal(slots, local),
            "slots_equal": torch.equal(slots.sort().values, local.sort().values),
            "unequal_bytes": int((actual != ref[stem + "_bytes"]).sum()),
            "bytes": actual.numel(),
        }
    return cache_diff


@torch.inference_mode()
def replay(args):
    block = DeepSeekV4Block(args.model, args.layer)
    report = []
    files = sorted((args.reference / str(args.layer)).glob("*.pt"))
    if not files:
        raise FileNotFoundError("no oracle captures")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"weights-{args.layer}.json").write_text(
        json.dumps(block.w.manifest)
    )
    for f in files:
        ref = torch.load(f, map_location="cuda:0", weights_only=True)
        pos = ref["positions"]
        if pos[0].item() == 0:
            cache = block.new_cache()
            if args.layer == 2:
                order_cache = block.new_cache()
        trace = {"measure_cutoff": True}
        block.forward(ref["hidden"], ref["ids"], pos, cache, trace=trace)
        if args.save_tp1 is not None:
            folder = args.save_tp1 / str(args.layer)
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    k: trace[k].cpu()
                    for k in (
                        "out",
                        "attention",
                        "ffn",
                        "expert_ids",
                        "routed",
                        "shared",
                    )
                },
                folder / f.name,
            )
        diff = {
            key: difference(trace[key], ref[key])
            for key in (
                "attention_in",
                "qkv",
                "attention",
                "ffn_in",
                "routing_weights",
                "ffn",
                "out",
            )
        }
        for k in ("q_last", "mla_last", "wo_b_input_last", "shared"):
            diff[k] = difference(trace[k], ref[k])
        # Hold the reference router and shared branch fixed to isolate Marlin.
        routed = block.experts(ref["ffn_in"], ref["routing_weights"], ref["expert_ids"])
        diff["fixed_route_ffn"] = difference(routed + ref["shared"], ref["ffn"])
        cutoff = None
        if block.hash_table is None:
            scores = torch.nn.functional.softplus(ref["gate_logits"].float()).sqrt()
            scores = scores + block.w["ffn.gate.bias"].float()
            k = block.c["num_experts_per_tok"]
            boundary = scores.topk(k + 1, dim=1).values
            gap = boundary[:, k - 1] - boundary[:, k]
            cutoff = {"min": gap.min().item(), "median": gap.median().item()}
        cache_diff = compare_cache(cache, trace, ref)
        # Expert ordering is immaterial if weights follow the same permutation.
        mismatch = (
            trace["expert_ids"].sort(1).values != ref["expert_ids"].sort(1).values
        ).any(1)
        selection = {}
        ordered_diff = None
        if "selected_chunks" in ref:
            expected = torch.cat(ref["selected_chunks"])
            actual = trace["compressed_ids"]
            # C128 pads different launches to different widths. Compare valid entries.
            width = max(expected.size(1), actual.size(1))

            def pad(ids, width):
                return torch.nn.functional.pad(ids, (0, width - ids.size(1)), value=-1)

            a, b = pad(actual, width), pad(expected, width)
            selection = {
                "rows": len(pos),
                "set_mismatches": int(
                    (a.sort(1).values != b.sort(1).values).any(1).sum()
                ),
                "order_mismatches": int((a != b).any(1).sum()),
            }
            if args.layer == 2:
                # Diagnostic only: repeat with identical order, using a separate cache.
                # This run must never supply the production result recorded above.
                from unittest.mock import patch

                if order_cache.length != pos[0].item():
                    raise AssertionError("diagnostic cache lost its prefix")
                with patch.object(
                    block.attn,
                    "select",
                    return_value=(expected.contiguous(), (expected >= 0).sum(1).int()),
                ):
                    controlled = {}
                    block.forward(
                        ref["hidden"], ref["ids"], pos, order_cache, trace=controlled
                    )
                ordered_diff = {
                    k: difference(controlled[k], ref[k])
                    for k in ("attention", "ffn", "out")
                }
        row = {
            "selection": selection,
            "expert_cutoff_margin": cutoff,
            "index_cutoff_margin_last": trace.get("index_cutoff"),
            "controlled_order": ordered_diff,
            "cache": cache_diff,
            "file": f.name,
            "first": pos[0].item(),
            "tokens": len(pos),
            "expert_set_mismatches": int(mismatch.sum()),
            "diff": diff,
        }
        report.append(row)
        print(
            args.layer,
            f.name,
            row["first"],
            len(pos),
            row["expert_set_mismatches"],
            {k: round(v["relative_rms"], 5) for k, v in diff.items()},
            flush=True,
        )
        (args.output / f"diff-{args.layer}.json").write_text(
            json.dumps(report, indent=2)
        )

        assert all(
            v["slots_equal"] and not v["unequal_bytes"] for v in cache_diff.values()
        ), row
        assert (
            selection.get("set_mismatches", 0) == 0
            and row["expert_set_mismatches"] == 0
        ), row
        # Compare identical reduction orders tightly; record native-order drift separately.
        comparable = ordered_diff or diff
        assert (
            diff["fixed_route_ffn"]["relative_rms"] < 0.001
            and comparable["out"]["relative_rms"] < 0.001
            and diff["out"]["relative_rms"] < 0.02
        ), row
        assert all(
            torch.isfinite(v).all()
            for v in (trace["qkv"], trace["attention"], trace["ffn"], trace["out"])
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("--save-tp1", type=Path)
    replay(parser.parse_args())
