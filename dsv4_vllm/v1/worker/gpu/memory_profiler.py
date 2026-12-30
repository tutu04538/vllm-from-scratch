"""GPU memory profiling & unified KV block sizing mirroring `vllm/v1/worker/gpu_worker.py`.

Runs an actual `profile_run()` dummy forward at `max_num_batched_tokens` over a temporary
2-block `UnifiedKVCachePool` to measure real peak activation + DeepGEMM scratch memory via
`torch.cuda.max_memory_allocated()`, eliminating all hand-tuned activation heuristics.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from math import ceil

from ....forward_context import set_forward_context
from ....model_executor.models.deepseek_v4.kv_cache import (
    FULL_HISTORY_BLOCK_SIZE,
    STATE_BLOCK_SIZES,
    SWA_BLOCK_SIZE,
    AttentionMetadata,
)
from ...kv_cache_interface import build_deepseek_v4_kv_cache_groups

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


@torch.inference_mode()
def profile_run_peak_activation(
    model,
    prefill_token_budget: int,
    device: torch.device,
) -> int:
    """Run a real dummy forward at `prefill_token_budget` on a 2-block dummy KV pool."""
    # Allocate a minimal 2-block dummy pool (~2 MiB) so all attention/compressor writes land safely on block 0.
    model.allocate_kv_caches(num_blocks=2)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    before_alloc = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    tp_size = max(1, model.vllm_config.parallel_config.tensor_parallel_size)
    n = ((max(1, prefill_token_budget) + tp_size - 1) // tp_size) * tp_size
    use_long_index = model.max_len >= 2052
    dummy_ids = torch.zeros(n, dtype=torch.int32, device=device)
    dummy_pos = torch.full(
        (n,), 2052 if use_long_index else 0, dtype=torch.int64, device=device
    )
    dummy_valid = torch.ones(n, dtype=torch.bool, device=device)
    dummy_swa_tbl = torch.zeros(
        (n, max(2, ceil(model.max_len / SWA_BLOCK_SIZE))),
        dtype=torch.int32,
        device=device,
    )
    dummy_hist_tbl = torch.zeros(
        (n, max(2, ceil(model.max_len / FULL_HISTORY_BLOCK_SIZE))),
        dtype=torch.int32,
        device=device,
    )
    dummy_c4_tbl = torch.zeros(
        (n, max(2, ceil(model.max_len / STATE_BLOCK_SIZES[4]))),
        dtype=torch.int32,
        device=device,
    )
    dummy_c128_tbl = torch.zeros(
        (n, max(2, ceil(model.max_len / STATE_BLOCK_SIZES[128]))),
        dtype=torch.int32,
        device=device,
    )
    dummy_scratch = torch.empty((n, 512), dtype=torch.float32, device=device)
    meta = AttentionMetadata(
        positions=dummy_pos,
        group_tables=(
            dummy_swa_tbl,
            dummy_swa_tbl,
            dummy_hist_tbl,
            dummy_c4_tbl,
            dummy_c128_tbl,
        ),
        valid_mask=dummy_valid,
        max_len=model.max_len,
        long_index=use_long_index,
        compress_scratch=dummy_scratch,
        fuse_c4_page_indices=True,
    )
    with set_forward_context(meta):
        hidden = model(dummy_ids, dummy_pos)
    _ = model.lm_head.greedy(hidden[:1])
    torch.cuda.synchronize(device)
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_activation = max(0, peak_alloc - before_alloc)

    del (
        hidden,
        meta,
        dummy_ids,
        dummy_pos,
        dummy_valid,
        dummy_swa_tbl,
        dummy_hist_tbl,
        dummy_c4_tbl,
        dummy_c128_tbl,
        dummy_scratch,
    )
    model.free_kv_caches()
    torch.cuda.empty_cache()
    return peak_activation


def determine_available_kv_blocks(
    model,
    initial_snapshot: dict[str, int],
    *,
    utilization: float = 0.94,
    budget_gib: float | None = None,
    prefill_token_budget: int = 2048,
    fixed_blocks: int | None = None,
) -> tuple[int, dict]:
    """Measure real peak activation via `profile_run()` and size unified `BlockPool`."""
    device = model.device
    ratios = model.layer_compress_ratios()
    _, bytes_per_block, *_ = build_deepseek_v4_kv_cache_groups(ratios)

    if fixed_blocks is not None:
        return fixed_blocks, {
            "blocks": fixed_blocks,
            "mode": "fixed",
            "bytes_per_block": bytes_per_block,
            "initial": initial_snapshot,
        }

    # Measure real peak activation memory via dummy forward (exact vLLM V1 profile_run!)
    peak_activation = profile_run_peak_activation(model, prefill_token_budget, device)

    torch.cuda.empty_cache()
    cur = memory_snapshot(device)
    total = initial_snapshot["total"]
    requested_budget = int(total * utilization) if budget_gib is None else int(budget_gib * GIB)
    baseline_other = initial_snapshot["device_used"] - initial_snapshot["reserved"]
    # Cap budget to physical VRAM actually available to this process (total - baseline_other)
    # so co-located external GPU processes cannot cause KV over-allocation and OOM.
    physical_avail = max(0, total - baseline_other)
    budget = min(requested_budget, physical_avail)
    non_kv_used = cur["device_used"] - baseline_other

    # Reserve measured peak activation + CUDA-Graph pool cushion; only truly free physical
    # VRAM outside `budget` (physical_avail - budget) counts toward the cushion.
    unreserved_vram = max(0, physical_avail - budget)
    has_dspark = bool(
        getattr(getattr(model, "vllm_config", None), "speculative_config", None)
        and model.vllm_config.speculative_config.method == "dspark"
    )
    target_cushion = int(3.45 * GIB) if has_dspark else int(2.0 * GIB)
    graph_cushion_inside_budget = max(0, target_cushion - unreserved_vram)
    available_for_kv = max(
        0, budget - non_kv_used - peak_activation - graph_cushion_inside_budget
    )
    selected = available_for_kv // bytes_per_block

    if dist.is_initialized():
        t = torch.tensor([selected], dtype=torch.int64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        selected = int(t.item())

    min_blocks = 64
    if selected < min_blocks:
        raise RuntimeError(
            f"GPU memory budget fits only {selected} unified KV blocks (< {min_blocks}): "
            f"available_for_kv={available_for_kv / GIB:.2f}GiB, "
            f"non_kv_used={non_kv_used / GIB:.2f}GiB, "
            f"peak_activation={peak_activation / GIB:.2f}GiB, "
            f"budget={budget / GIB:.2f}GiB"
        )

    ledger = {
        "blocks": selected,
        "mode": "profile_run",
        "budget_gib": budget / GIB,
        "non_kv_used_gib": non_kv_used / GIB,
        "peak_activation_gib": peak_activation / GIB,
        "available_kv_gib": available_for_kv / GIB,
        "bytes_per_block": bytes_per_block,
    }
    return selected, ledger
