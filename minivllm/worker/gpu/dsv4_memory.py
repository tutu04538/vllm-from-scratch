"""Measure DeepSeek V4 startup memory and size its physical KV pools."""

from contextlib import suppress
from math import ceil

import torch
import torch.distributed as dist

from ...models.deepseek_v4.layout import (
    DEFAULT_PREFILL_TOKEN_BUDGET,
    PAGE,
    CacheLayout,
)
from .dsv4_runner import CAPTURE_SIZES, DEFAULT_C4_AUX_STREAMS, DeepseekV4Runner

MIB = 1024**2
GIB = 1024**3


def memory_snapshot(device):
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    return {
        "allocated": torch.cuda.memory_allocated(device),
        "reserved": reserved,
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
        "device_used": total - free,
        "non_pytorch_device_used": max(0, total - free - reserved),
        "total": total,
    }


def _exercise(runner, ledger):
    device = runner.device
    runner.table[1, :] = torch.arange(1, runner.table.size(1) + 1, device=device)
    width = len(runner.owners)
    late = width // 2
    fresh = width - late
    fresh_pages = ceil(fresh / PAGE)
    runner.table[2, :fresh_pages] = (
        torch.arange(1, fresh_pages + 1, device=device) + runner.table.size(1)
    )
    runner.step(
        [100] * width,
        range(width),
        [1] * width,
        rows=width,
        decode=False,
        sample_rows=[width - 1],
    )
    ledger[f"prefill_{width}"] = memory_snapshot(device)
    # Separate request and a late-context chunk to exercise maximum-width
    # indexer scratch, page-boundary reads and the mixed eager path.
    runner.cache_tables.clear()
    end = runner.model.max_len - 1
    tail = list(range(end - late, end))
    runner.step(
        [100] * width,
        tail + list(range(fresh)),
        [1] * late + [2] * fresh,
        rows=width,
        decode=False,
        sample_rows=[late - 1, width - 1],
    )
    ledger[f"mixed_{width}"] = memory_snapshot(device)
    runner.step([100], [runner.model.max_len - 1], [1], rows=128, decode=True)
    ledger["long_decode_128"] = memory_snapshot(device)
    runner.cache_tables.clear()
    for pool in runner.cache_tables.pools:
        pool.peak_used = 0
    runner.table.zero_()
    runner.replays.clear()
    runner.eager.clear()


def _profile_blocks(max_len, width):
    # One request occupies the last context rows and another starts at zero.
    fresh_rows = width - width // 2
    return max(150, 1 + ceil(max_len / PAGE) + ceil(fresh_rows / PAGE))


def _warm(model, runner, ledger, capture):
    device = model.device
    ledger["kv_bytes"] = model.cache_bytes()
    ledger["kv_allocated"] = memory_snapshot(device)
    ledger["runner_buffers"] = {
        "full_logits": 0 if runner.output is None else runner.output.nbytes,
        "sampled_ids": runner.sampled.nbytes,
        "shared_c128_scratch": runner.compress_scratch.nbytes,
        "cache_page_tables": sum(
            pool.table.gpu.nbytes for pool in runner.cache_tables.pools
        ),
        "max_c4_index_scores": len(runner.owners)
        * ((model.max_len + 255) // 256)
        * 64
        * 4,
    }
    if capture:
        runner.capture()
        ledger["capture"] = runner.capture_memory
    ledger["after_capture"] = memory_snapshot(device)
    if model.max_len == 9216 and model.layout.blocks >= _profile_blocks(
        model.max_len, len(runner.owners)
    ):
        _exercise(runner, ledger)
    return runner


def size_runner(
    model,
    initial,
    *,
    blocks=None,
    utilization=0.94,
    budget_gib=None,
    prefill_token_budget=DEFAULT_PREFILL_TOKEN_BUDGET,
    runner_type=DeepseekV4Runner,
    capture=True,
    c4_aux_streams=DEFAULT_C4_AUX_STREAMS,
    decode_options=None,
):
    """Return a warmed runner and per-rank evidence for the selected capacity."""
    device = model.device
    if not 0 < prefill_token_budget <= model.max_len:
        raise ValueError("prefill token budget must be between 1 and max model length")
    width = max(prefill_token_budget, max(CAPTURE_SIZES))
    # Existing custom runner factories can keep their one-model signature.
    runner_options = {"c4_aux_streams": True} if c4_aux_streams else {}
    if decode_options is not None:
        runner_options["decode_options"] = decode_options
    ledger = {
        "initial": initial,
        "weights": memory_snapshot(device),
        "prefill_token_budget": prefill_token_budget,
        "runner_capacity": width,
    }
    if getattr(model, "draft", None):
        draft = model.draft
        ledger["dspark"] = {
            "resident_bytes_before_runner": draft.resident_bytes,
            "draft_window_bytes": draft.cache.nbytes,
            "feature_buffer_bytes": width * len(draft.layers) * model.config["hidden_size"] * 2,
            "verifier": draft.verifier, "candidates": draft.candidates,
            "max_batch_per_replica": draft.max_batch,
        }
    if not 0 < utilization <= 1 or (budget_gib is not None and budget_gib <= 0):
        raise ValueError("invalid GPU memory budget")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    if blocks is None:
        probe_blocks = _profile_blocks(model.max_len, width)
        model.allocate_cache(probe_blocks, max_batch_tokens=width)
        probe = {}
        provisional = runner_type(model, **runner_options)
        _warm(model, provisional, probe, capture)
        ledger["probe"] = probe
        measured = list(probe["capture"].values()) if capture else []
        peak_device = max(
            [r["device_used"] for r in probe.values() if "device_used" in r]
            + [initial["total"] - r["free"] for r in measured]
        )
        # Account for allocator segments persisting across phases, plus the
        # device-level allocations measured beyond those segments.
        peak_device = max(
            peak_device,
            torch.cuda.max_memory_reserved(device)
            + max(
                r["non_pytorch_device_used"]
                for r in probe.values()
                if "device_used" in r
            ),
        )
        budget = int(initial["total"] * utilization)
        if budget_gib is not None:
            budget = min(budget, initial["device_used"] + int(budget_gib * GIB))
        cache_bytes = sum(probe["kv_bytes"].values())
        available = cache_bytes + budget - peak_device - 384 * MIB
        ratios = [block.attn.r for block in model.blocks]
        low, high = 2, model.layout.max_blocks
        while low < high:
            mid = (low + high + 1) // 2
            layout = CacheLayout(mid, model.max_requests, model.max_len, width)
            if sum(layout.sizes(ratios).values()) <= available:
                low = mid
            else:
                high = mid - 1
        common = torch.tensor(low, device=device)
        dist.all_reduce(common, op=dist.ReduceOp.MIN)
        blocks = int(common)
        provisional.close()
        del provisional
        model.caches.clear()
        torch.cuda.empty_cache()
        ledger["budget"] = {
            "probe_peak_device": peak_device,
            "bytes": budget,
            "margin": 384 * MIB,
            "local_candidate": low,
            "selected": blocks,
        }
        if blocks < probe_blocks:
            raise RuntimeError(
                f"GPU memory budget does not fit the {probe_blocks}-page profile "
                f"(selected={blocks}, peak={peak_device / GIB:.2f}GiB, "
                f"budget={budget / GIB:.2f}GiB, available={available / GIB:.2f}GiB)"
            )
        torch.cuda.reset_peak_memory_stats(device)
    model.allocate_cache(blocks, max_batch_tokens=width)
    runner = runner_type(model, **runner_options)
    try:
        _warm(model, runner, ledger, capture)
    except BaseException:
        with suppress(RuntimeError):
            runner.close()
        raise
    return runner, ledger
