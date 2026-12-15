"""Translate sorted C4 top-k entries to physical cache slots, one program per row."""

import torch
import triton
import triton.language as tl

DEFAULT_HISTORY_PAGE = 256


@triton.jit
def _translate(logical, pages, available, ids, lengths,
               LOGICAL_ROW: tl.constexpr, LOGICAL_COL: tl.constexpr,
               PAGE_ROW: tl.constexpr, PAGE_COL: tl.constexpr,
               MAX_LEN: tl.constexpr, PAGE_SIZE: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    entry = tl.load(logical + row * LOGICAL_ROW + col * LOGICAL_COL)
    last = tl.minimum(tl.maximum(entry * 4 + 3, 0), MAX_LEN - 1)
    page = tl.load(pages + row * PAGE_ROW + (last // PAGE_SIZE) * PAGE_COL)
    length = tl.minimum(tl.load(available + row), WIDTH)
    slot = page * (PAGE_SIZE // 4) + (last % PAGE_SIZE) // 4
    tl.store(ids + row * WIDTH + col, tl.where(col < length, slot, -1))
    tl.store(lengths + row, length)


def c4_page_indices(logical, pages, available, max_len, page_size: int = DEFAULT_HISTORY_PAGE):
    ids = torch.empty(logical.shape, dtype=torch.int32, device=logical.device)
    lengths = torch.empty_like(available)
    _translate[(len(logical),)](
        logical, pages, available, ids, lengths, *logical.stride(), *pages.stride(),
        max_len, page_size, 512,
    )
    return ids, lengths
