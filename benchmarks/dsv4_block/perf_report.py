"""Aggregate the paired 004 client, scheduler, CUDA and vLLM records."""

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def line_records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def client_summary(data):
    rows = data["rows"]
    wall = data.get("wall_s", data.get("wall"))
    total = sum(r["n"] for r in rows)
    return {
        "requests": len(rows),
        "input_tokens": sum(r["input"] for r in rows),
        "output_tokens": total,
        "wall_s": wall,
        "output_tok_s": total / wall,
        "mean_ttft_ms": statistics.mean(r["ttft"] for r in rows),
        "mean_tpot_ms": statistics.mean(r["tpot"] for r in rows),
        "p95_ttft_ms": sorted(r["ttft"] for r in rows)[int(0.95 * len(rows))],
        "worst_ttft_ms": max(r["ttft"] for r in rows),
        "worst_tpot_ms": max(r["tpot"] for r in rows),
        "slowest": max(
            (
                {
                    "index": r.get("index", i),
                    "wall_s": r["wall"],
                    "input": r["input"],
                    "output": r["n"],
                    "ttft_ms": r["ttft"],
                    "tpot_ms": r["tpot"],
                }
                for i, r in enumerate(rows)
            ),
            key=lambda r: r["wall_s"],
        ),
    }


def scheduler(path, client):
    result = {}
    previous_preemptions = 0
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            name = row["run"]
            if name not in client:
                continue
            r = result.setdefault(
                name,
                {
                    "engine_s": 0,
                    "first_step": row["t"] - row["step_s"],
                    "steps": 0,
                    "rows": 0,
                    "emitted": 0,
                    "graph_steps": 0,
                    "graph_engine_s": 0,
                    "mixed_engine_s": 0,
                    "graph_active_rows": 0,
                    "peak_running": 0,
                    "peak_waiting": 0,
                    "zero_free_steps": 0,
                    "minimum_free": 10**9,
                    "preemptions": 0,
                    "fallbacks": Counter(),
                    "buckets": Counter(),
                    "completed": [],
                    "longest_tick_gap": None,
                },
            )
            r["steps"] += 1
            r["engine_s"] += row["step_s"]
            r["rows"] += row["active"]
            r["emitted"] += row["emitted"]
            r["peak_running"] = max(r["peak_running"], row["running"])
            r["peak_waiting"] = max(r["peak_waiting"], row["waiting"])
            r["minimum_free"] = min(r["minimum_free"], row["free_pages"])
            r["zero_free_steps"] += row["free_pages"] == 0
            r["preemptions"] += row["preemptions"] - previous_preemptions
            previous_preemptions = row["preemptions"]
            if row["bucket"]:
                r["graph_steps"] += 1
                r["graph_engine_s"] += row["step_s"]
                r["graph_active_rows"] += row["active"]
                r["buckets"][row["bucket"]] += 1
            else:
                r["fallbacks"][row["fallback"]] += 1
                r["mixed_engine_s"] += row["step_s"]
            r["completed"].extend(int(k.split("/")[1]) for k in row["finished"])
            if "last_tick" in r:
                gap = row["t"] - r["last_tick"]
                if r["longest_tick_gap"] is None or gap > r["longest_tick_gap"]["s"]:
                    r["longest_tick_gap"] = {
                        "s": gap,
                        "engine_step_s": row["step_s"],
                        "tick": row["tick"],
                        "bucket": row["bucket"],
                        "rows": row["active"],
                    }
            r["last_tick"] = row["t"]
    for name, r in result.items():
        rows = {x["index"]: x for x in client[name]["rows"]}
        finished = [rows[i] for i in r["completed"]]
        assert (
            len(set(r["completed"])) == len(finished)
            and sum(x["n"] for x in finished) == r["emitted"]
        )
        r["dp_tail_s"] = max(x["finished"] for x in finished)
        r["extra_forward_rows"] = r["rows"] - sum(
            x["input"] + x["n"] - 1 for x in finished
        )
        assert r["extra_forward_rows"] >= 0
        r["mean_active_graph_batch"] = r["graph_active_rows"] / max(r["graph_steps"], 1)
        r["tick_span_s"] = r["last_tick"] - r["first_step"]
    if "long" in result:
        r = result["long"]
        bins = [Counter() for _ in range(10)]
        prev = None
        for row in line_records(path):
            if row["run"] != "long":
                prev = row["preemptions"]
                continue
            j = min(9, int(10 * (row["t"] - r["first_step"]) / r["tick_span_s"]))
            b = bins[j]
            b["ticks"] += 1
            b["running_sum"] += row["running"]
            b["waiting_sum"] += row["waiting"]
            b["free_pages_sum"] += row["free_pages"]
            b["emitted"] += row["emitted"]
            b["finished"] += len(row["finished"])
            b["graph_ticks"] += bool(row["bucket"])
            b["preemptions"] += row["preemptions"] - (prev or 0)
            prev = row["preemptions"]
        r["deciles"] = bins
    return result


def gpu_profile(path):
    trace = read(path)
    kernels = [
        e
        for e in trace["traceEvents"]
        if e.get("cat") == "kernel" and e.get("dur", 0) > 0
    ]
    groups = Counter()
    names = Counter()
    spans = []
    for e in kernels:
        k = e["name"].lower()
        if "nccl" in k:
            group = "TP/EP collectives"
        elif "marlin" in k:
            group = "Marlin GEMMs"
        elif any(
            x in k
            for x in [
                "_layout",
                "_counts",
                "moe_sum",
                "moesum",
                "softplus",
                "silu_and_mul",
            ]
        ):
            group = "expert routing, packing and activation"
        elif any(
            x in k for x in ["sparse_mla", "sparsemla", "sparse_decode", "sparsedecode"]
        ):
            group = "sparse MLA"
        elif any(
            x in k
            for x in ["mqa", "indexer", "radixsort", "segmented_sort", "sortkernel"]
        ):
            group = "indexer and sort"
        elif any(x in k for x in ["gemm", "einsum", "cutlass", "matmul"]):
            group = "other GEMM and projections"
        else:
            group = "other"
        groups[group] += e["dur"]
        names[e["name"]] += e["dur"]
        spans.append((e["ts"], e["ts"] + e["dur"]))
    if not spans:
        raise ValueError("no CUDA kernels were recorded")
    spans.sort()
    start, end = spans[0]
    busy = 0
    for a, b in spans[1:]:
        if a > end:
            busy += end - start
            start = a
        end = max(end, b)
    busy += end - start
    return {
        "kernels": len(kernels),
        "graph_launches": sum(
            "cudaGraphLaunch" in e.get("name", "") and e.get("ph") == "X"
            for e in trace["traceEvents"]
        ),
        "sum_kernel_ms": sum(groups.values()) / 1000,
        "gpu_busy_union_ms": busy / 1000,
        "span_ms": (end - spans[0][0]) / 1000,
        "category_ms": {k: t / 1000 for k, t in groups.most_common()},
        "top_kernels_ms": [(k, v / 1000) for k, v in names.most_common(30)],
    }


def peak_device_memory(path):
    mem = {}
    with path.open() as f:
        for row in csv.reader(f):
            if len(row) == 5 and row[1].strip().isdigit():
                rank = int(row[1])
                mem[rank] = max(mem.get(rank, 0), int(row[2]))
    return mem


def aggregate(args):
    runs = ["warmup", "short1", "short2", "short3", "long"]
    own = args.root / "original"
    pair = args.root / "paired-vllm"
    old = args.baseline / "dp4-marlin-tuned"
    client = {n: read(own / (n + ".json")) for n in [*runs, "profile"]}
    paired = {n: read(pair / (n + ".json")) for n in runs}
    archive = dict(zip(runs[:4], line_records(old / "results.jsonl")))
    archive["long"] = read(old / "public-256.json")
    sources = {"self": client, "paired_vllm": paired, "archived_vllm": archive}
    summary = {k: {n: client_summary(v[n]) for n in runs} for k, v in sources.items()}
    for data in summary.values():
        data["short_median"] = {
            k: statistics.median(data[n][k] for n in runs[1:4])
            for k in ("wall_s", "output_tok_s", "mean_ttft_ms", "mean_tpot_ms")
        }
    prefix = {}
    for n in runs[1:]:
        a = sorted(client[n]["rows"], key=lambda r: r["index"])
        b = sorted(paired[n]["rows"], key=lambda r: r["index"])
        assert len(a) == len(b) == 256
        for x, y in zip(a, b):
            assert (x["index"], x["input"], x["n"]) == (y["index"], y["input"], y["n"])
        prefix[n] = {
            k: sum(x["first_ids"][:i] == y["first_ids"][:i] for x, y in zip(a, b))
            for i, k in ((1, "top1_equal"), (16, "first16_equal"))
        }
        example = next(
            ((x, y) for x, y in zip(a, b) if x["first_ids"] != y["first_ids"]), None
        )
        if example:
            x, y = example
            t = next(
                j
                for j, (u, v) in enumerate(zip(x["first_ids"], y["first_ids"]))
                if u != v
            )
            prefix[n]["first_mismatch_example"] = {
                "request_index": x["index"],
                "output_position_0based": t,
                "self_token": x["first_ids"][t],
                "vllm_token": y["first_ids"][t],
                "matched_output_prefix": x["first_ids"][:t],
            }
    dps = [scheduler(own / f"dp{i}.jsonl", client) for i in range(2)]
    ranks = [read(own / f"rank-{r}.json") for r in range(8)]
    trace_dir = args.root / "pure-decode"
    if not (trace_dir / "profile-step.json").exists():
        trace_dir = own
    dispatch = read(trace_dir / "profile-step.json")
    if not dispatch["bucket"] or dispatch["fallback"] is not None:
        raise ValueError("profiled step did not replay a decode graph")
    report = {
        "client": summary,
        "dp": dps,
        "prefix": prefix,
        "ranks": ranks,
        "device_peak_used_MiB": peak_device_memory(own / "gpus.csv"),
        "vllm_device_peak_used_MiB": peak_device_memory(pair / "gpus.csv"),
        "profile": gpu_profile(trace_dir / "decode-trace.json"),
        "profile_dispatch": dispatch,
    }
    if (own / "mixed-trace.json").exists():
        report["mixed_profile"] = gpu_profile(own / "mixed-trace.json")
    (args.root / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    aggregate(parser.parse_args())
