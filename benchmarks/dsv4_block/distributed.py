"""Replay real TP1 and vLLM captures through two TP4 replicas sharing eight EP ranks."""

import argparse
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from replay import compare_cache, difference
from safetensors import safe_open

from minivllm.models.deepseek_v4.block import DeepSeekV4Block
from minivllm.models.deepseek_v4.kernels import experts
from minivllm.models.deepseek_v4.parallel import LayerParallel


def gather_records(value, world):
    values = [None] * world
    dist.all_gather_object(values, value)
    return values


def check_transport(p, device):
    """Both replicas target expert 225 (rank 7) and expert 96 (rank 3)."""
    results = []
    for n in ((4, 4), (1, 7), (0, 5), (3, 0), (0, 0), (6, 3)):
        x = (torch.arange(n[p.replica], device=device) + 100 * (p.replica + 1)).float()[
            :, None
        ]
        ids = torch.tensor([225, 96], device=device, dtype=torch.int32).repeat(
            len(x), 1
        )
        gates = torch.tensor([0.25, 0.75], device=device).repeat(len(x), 1)

        def owned(rows, weights, chosen):
            mask = chosen // 32 == p.rank
            return ((rows + chosen) * weights * mask).sum(1, keepdim=True)

        trace = {}
        output = p.routed(x, gates, ids, owned, trace)
        expected = x + 0.25 * 225 + 0.75 * 96
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        results.append(
            {
                "counts": n,
                "input": x.flatten().tolist(),
                "output": output.flatten().tolist(),
                **trace,
            }
        )
    return results


def check_weights(block, model):
    w, p = block.w, block.parallel
    replicated = hashlib.sha256()
    for k, v in sorted(w.tensors.items()):
        if k in ("attn.qkv.weight", "attn.qkv.scale") or (
            w.prefix + k in w.manifest and w.manifest[w.prefix + k]["axis"] is None
        ):
            replicated.update(v.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    digests = gather_records(replicated.hexdigest(), p.world)
    assert len(set(digests)) == 1
    count = 0
    for local in (0, len(w.local_experts) - 1):
        expert = w.local_experts.start + local
        for j, (proj, packed, scale) in enumerate(
            (
                ("w1", block.packed[0], block.packed[2]),
                ("w2", block.packed[1], block.packed[3]),
            )
        ):
            name = w.prefix + f"ffn.experts.{expert}.{proj}."
            with safe_open(
                model / w.manifest[name + "weight"]["shard"], framework="pt"
            ) as f:
                raw = f.get_tensor(name + "weight")
            with safe_open(
                model / w.manifest[name + "scale"]["shard"], framework="pt"
            ) as f:
                sf = f.get_tensor(name + "scale")
            n, khalf = raw.shape
            k = 2 * khalf
            cols = torch.tensor([0, 1, 31, 32, k - 1])
            codes = (raw.view(torch.uint8)[:, cols // 2] >> (4 * (cols % 2))) & 15
            levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
            expected = (
                levels[(codes % 8).long()]
                * torch.where(codes < 8, 1, -1)
                * sf.float()[:, cols // 32]
            ).T
            probe = torch.zeros((len(cols), k), device=w.device, dtype=torch.bfloat16)
            probe[torch.arange(len(cols)), cols] = 1
            ids = torch.zeros((len(cols), 1), device=w.device, dtype=torch.int32)
            aligned = experts.align(ids, 1, 8, None)
            actual = experts.gemm(
                probe,
                packed[local : local + 1],
                scale[local : local + 1],
                block.workspace,
                aligned,
                torch.ones_like(ids, dtype=torch.float32),
                8,
                1,
                False,
                n * (2 if j == 0 else 1),
            )
            torch.testing.assert_close(
                actual[:, :n].cpu().float(), expected, rtol=0, atol=0
            )
            count += expected.numel()
    return count, digests[0]


def row_set(x, y):
    return int((x.sort(-1).values != y.sort(-1).values).any(-1).sum())


def owned_bytes(w):
    tensors = [*w.w.tensors.values(), *w.packed, w.workspace, w.attn.trig, *w.attn.wo]
    for pair in w.w.fp8.values():
        tensors.extend(pair)
    tensors.extend(w.attn.pool_weights.values())
    if w.hash_table is not None:
        tensors.append(w.hash_table)
    if w.ownership is not None:
        tensors.append(w.ownership)
    stores = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors
    }
    return sum(stores.values()) - w.workspace.nbytes


def cache_bytes(cache):
    return sum(
        t.nbytes
        for t in (
            [cache.swa.data]
            + ([cache.compressed.data] if cache.compressed is not None else [])
            + ([cache.index_pages] if cache.index_pages is not None else [])
            + list(cache.pool_states.values())
        )
    )


@torch.inference_mode()
def validate(args, p, device, layer):
    torch.cuda.reset_peak_memory_stats()
    block = DeepSeekV4Block(args.model, layer, device=device, parallel=p)
    probes, digest = check_weights(block, args.model)
    owner = block.w.local_experts
    rank_info = {
        "rank": p.rank,
        "gpu": str(device),
        "dp": p.replica,
        "tp_rank": p.shard,
        "tp_members": list(range(p.replica * 4, p.replica * 4 + 4)),
        "ep_rank": p.rank,
        "ep_members": list(range(8)),
        "experts": [owner.start, owner.stop],
        "q_heads": block.attn.heads,
        "probed_weights": probes,
        "replicated_sha256": digest,
        "sharded_weights": {
            k: v for k, v in block.w.manifest.items() if v["axis"] is not None
        },
    }
    assert block.attn.heads == 16 and len(block.packed[0]) == 32
    ranks = gather_records(rank_info, 8)
    if p.rank == 0:
        print("layer topology", layer, ranks, flush=True)
    assert [e for rank in ranks for e in range(*rank["experts"])] == list(range(256))
    schedules = ([0, 3, 6, 9, 12, None], [3, None, 0, 12, 9, 6])
    cache = block.new_cache()
    records = []
    short_outputs = {}
    for entry in schedules[p.replica]:
        if entry is not None:
            cache.reset()
        for step in range(3):
            profile = {}
            trace = {"ep_profile": profile}
            if entry is None:
                input_ids = torch.empty(0, device=device, dtype=torch.long)
                h = torch.empty((0, 4, 4096), device=device, dtype=torch.bfloat16)
                before = cache.length
                state = [t.clone() for t in cache_tensors(cache)]
                block.forward(h, input_ids, input_ids, cache, trace=trace)
                # Match the fixed-route diagnostic collective on the live replica.
                gates = torch.empty((0, 6), device=device)
                p.routed(h[:, 0], gates, gates.int(), block.experts)
                assert cache.length == before and all(
                    torch.equal(t, u) for t, u in zip(state, cache_tensors(cache))
                )
                records.append(
                    {"idle": True, "step": step, "cache_length": before, "ep": profile}
                )
                continue
            file = f"{entry + step:04}.pt"
            ref = torch.load(
                args.oracle / str(layer) / file, map_location=device, weights_only=True
            )
            single = torch.load(
                args.tp1 / str(layer) / file, map_location=device, weights_only=True
            )
            out = block.forward(
                ref["hidden"], ref["ids"], ref["positions"], cache, trace=trace
            )
            # Fix inputs, IDs, gates and the shared contribution for an independent EP check.
            fixed = p.routed(
                ref["ffn_in"], ref["routing_weights"], ref["expert_ids"], block.experts
            )
            fixed_diff = difference(fixed + ref["shared"], ref["ffn"])
            _, same_input_ids = block.route(ref["ffn_in"], ref["ids"])
            vs_ref = {
                k: difference(trace[k], ref[k])
                for k in ("attention", "ffn_in", "ffn", "out", "shared")
            }
            vs_single = {
                k: difference(trace[k], single[k])
                for k in ("attention", "routed", "ffn", "out", "shared")
            }
            ids_delta = row_set(trace["expert_ids"], ref["expert_ids"])
            same_ids_delta = row_set(same_input_ids, ref["expert_ids"])
            record = {
                "file": file,
                "tokens": len(out),
                "start": int(ref["positions"][0]),
                "dp": p.replica,
                "cache_length": cache.length,
                "ep": profile,
                "vllm": vs_ref,
                "tp1": vs_single,
                "expert_set_mismatches": ids_delta,
                "fixed_input_expert_set_mismatches": same_ids_delta,
                "fixed_route_ffn": fixed_diff,
            }
            if "compressed_ids" in trace:
                reference = torch.cat(ref["selected_chunks"])
                actual = trace["compressed_ids"]
                width = max(reference.size(1), actual.size(1))

                def pad_last(matrix, width):
                    return torch.nn.functional.pad(
                        matrix, (0, width - matrix.size(1)), value=-1
                    )

                record["sparse_set_mismatches"] = row_set(
                    pad_last(reference, width), pad_last(actual, width)
                )
                assert record["sparse_set_mismatches"] == 0
            if block.hash_table is None and ids_delta:
                scores = (
                    torch.nn.functional.softplus(ref["gate_logits"].float()).sqrt()
                    + block.w["ffn.gate.bias"]
                )
                top = scores.topk(7).values
                changed = (
                    trace["expert_ids"].sort(1).values
                    != ref["expert_ids"].sort(1).values
                ).any(1)
                gap = (top[:, 5] - top[:, 6])[changed]
                record["changed_reference_cutoff_gap"] = {
                    "min": float(gap.min()),
                    "max": float(gap.max()),
                }
            if file in ("0000.pt", "0003.pt"):
                short_outputs[file] = out.clone()
            record["visible_kv"] = compare_cache(cache, trace, ref)
            assert all(
                v["slots_equal"] and not v["unequal_bytes"]
                for v in record["visible_kv"].values()
            )
            start_head = p.shard * block.attn.heads
            qref = ref["q_last"][start_head : start_head + block.attn.heads]
            record["q_shard"] = difference(trace["q_last"], qref)
            assert record["q_shard"]["max_abs"] == 0
            err = (out.float() - ref["out"].float()).flatten(1).norm(dim=1)
            per_token = err / ref["out"].float().flatten(1).norm(dim=1).clamp_min(1e-20)
            record["max_token_out_rrms"] = per_token.max().item()
            records.append(record)
            if p.shard == 0:
                print(
                    layer,
                    p.replica,
                    file,
                    "ref",
                    round(vs_ref["out"]["relative_rms"], 5),
                    "tp1",
                    round(vs_single["out"]["relative_rms"], 5),
                    "fixed",
                    round(fixed_diff["relative_rms"], 5),
                    "routes",
                    ids_delta,
                    flush=True,
                )
            assert torch.isfinite(out).all() and same_ids_delta == 0
            assert (
                fixed_diff["relative_rms"] < 0.015
                and max(vs_ref["out"]["relative_rms"], vs_single["out"]["relative_rms"])
                < 0.08
            ), record
    # Ragged local requests and a missing request on the other replica.
    files = ["0000.pt", "0003.pt"] if p.replica == 0 else ["0003.pt"]
    batch = torch.full(
        (len(files), 128, 4, 4096), torch.nan, dtype=torch.bfloat16, device=device
    )
    ids = torch.full((len(files), 128), -999, dtype=torch.long, device=device)
    pos = ids.clone()
    lengths = []
    owners = []
    for i, file in enumerate(files):
        ref = torch.load(
            args.oracle / str(layer) / file, map_location=device, weights_only=True
        )
        n = len(ref["ids"])
        batch[i, :n], ids[i, :n], pos[i, :n] = (
            ref["hidden"],
            ref["ids"],
            ref["positions"],
        )
        lengths.append(n)
        owners.append(block.new_cache())
    padded = block.forward_batch(batch, ids, pos, lengths, owners)
    ragged_diff = []
    for i, (file, n) in enumerate(zip(files, lengths)):
        delta = difference(padded[i, :n], short_outputs[file])
        assert (
            delta["relative_rms"] < 0.02
            and owners[i].length == n
            and not padded[i, n:].count_nonzero()
        )
        ragged_diff.append(delta)
    rank_info.update(padded_batch_lengths=lengths, padded_vs_single_request=ragged_diff)
    rank_info.update(
        weight_and_aux_bytes=owned_bytes(block),
        kv_state_bytes=cache_bytes(cache),
        marlin_workspace_bytes=block.workspace.nbytes,
        peak_allocated=torch.cuda.max_memory_allocated(),
    )
    gathered = gather_records({"rank": rank_info, "steps": records}, 8)
    if p.rank == 0:
        (args.out / f"layer-{layer}.json").write_text(json.dumps(gathered, indent=2))


def cache_tensors(c):
    return [
        c.swa.data,
        *([c.compressed.data] if c.compressed else []),
        *([c.index_pages] if c.index_pages is not None else []),
        *c.pool_states.values(),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "oracle", "tp1", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 2, 3])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=4))
    try:
        p = LayerParallel.eight_gpu(sequence_parallel=False)
        transport = gather_records(check_transport(p, device), 8)
        if p.rank == 0:
            (args.out / "transport.json").write_text(json.dumps(transport, indent=2))
        for layer in args.layers:
            validate(args, p, device, layer)
        if p.rank == 0:
            print("VERIFIED", flush=True)
    finally:
        dist.destroy_process_group()
