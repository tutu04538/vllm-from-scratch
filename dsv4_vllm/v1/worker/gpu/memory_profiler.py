"""GPU memory profiling & KV block auto-sizing mirroring `vllm/v1/worker/gpu_worker.py`."""

from __future__ import annotations

from math import ceil

import torch
import torch.distributed as dist

from ....model_executor.models.deepseek_v4.layout import PAGE, CacheLayout

GIB = 1024**3


def memory_snapshot(device: torch.device) -> dict[str, int]:
    free, total = torch.cuda.mem_get_info(device)
    return {
        "total": total,
        "free": free,
        "device_used": total - free,
        "allocated": torch.cuda.memory_allocated(device),
        "reserved": torch.cuda.memory_reserved(device),
    }


def _profile_blocks(max_len: int, width: int) -> int:
    return ceil(max(max_len, width) / PAGE) + 1


def determine_available_kv_blocks(
    model,
    initial_snapshot: dict[str, int],
    *,
    utilization: float = 0.94,
    budget_gib: float | None = None,
    prefill_token_budget: int = 2048,
    fixed_blocks: int | None = None,
) -> tuple[int, dict]:
    """Determine maximum KV block count fitting within `utilization` across all ranks."""
    device = model.device
    mc = model.vllm_config.model_config
    ratios = [mc.compress_ratios[layer.layer_idx] for layer in model.model.layers]
    max_requests = model.max_requests
    width = max(prefill_token_budget, max_requests)

    if fixed_blocks is not None:
        return fixed_blocks, {
            "blocks": fixed_blocks,
            "mode": "fixed",
            "initial": initial_snapshot,
        }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    total = initial_snapshot["total"]
    budget = int(total * utilization) if budget_gib is None else int(budget_gib * GIB)
    baseline_other = initial_snapshot["device_used"] - initial_snapshot["reserved"]
    probe_blocks = _profile_blocks(model.max_len, width)

    # Exact CacheLayout byte accounting via binary search (CacheLayout size is concave
    # in `blocks`, so linear slope interpolation over-allocates in the mid-range and
    # under-allocates near the floor).
    def _layout_bytes(n_blocks: int) -> int:
        return sum(
            CacheLayout(n_blocks, max_requests, model.max_len, width)
            .sizes(ratios)
            .values()
        )

    low_layout = CacheLayout(probe_blocks, max_requests, model.max_len, width)
    low_bytes = _layout_bytes(probe_blocks)
    max_blocks = low_layout.max_blocks

    cur = memory_snapshot(device)
    # Reserve activation headroom (~0.6 GiB inside budget, matching vLLM peak activation
    # profiling) while guaranteeing at least 2.4 GiB total headroom below physical VRAM
    # for CUDA graph capture + NCCL/allocator slack.
    act_headroom_gib = 0.6 + 0.25 * max(0.0, (prefill_token_budget - 2048) / 1024.0)
    unreserved_vram = max(0, total - budget)
    capture_headroom = max(int(act_headroom_gib * GIB), int((1.8 + act_headroom_gib) * GIB) - unreserved_vram)
    used_now = cur["device_used"] - baseline_other + capture_headroom
    available_for_kv = max(0, budget - used_now)

    selected = probe_blocks
    if available_for_kv >= low_bytes:
        lo, hi = probe_blocks, max_blocks
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _layout_bytes(mid) <= available_for_kv:
                lo = mid
            else:
                hi = mid - 1
        selected = lo
    selected_bytes = _layout_bytes(selected)
    bytes_per_block = selected_bytes / max(1, selected)

    if dist.is_initialized():
        t = torch.tensor([selected], dtype=torch.int64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        selected = int(t.item())

    if selected < probe_blocks:
        raise RuntimeError(
            f"GPU memory budget does not fit minimum {probe_blocks}-block profile "
            f"(available_for_kv={available_for_kv / GIB:.2f}GiB, budget={budget / GIB:.2f}GiB)"
        )
    ledger = {
        "blocks": selected,
        "mode": "auto",
        "budget_gib": budget / GIB,
        "used_before_kv_gib": (cur["device_used"] - baseline_other) / GIB,
        "bytes_per_block": bytes_per_block,
    }
    return selected, ledger
