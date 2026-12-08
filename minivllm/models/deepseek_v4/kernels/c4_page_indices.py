"""Translate one row of sorted C4 top-k entries to physical cache slots."""

import torch
import triton
import triton.language as tl

from ..layout import PAGE


@triton.jit
def _translate(logical, pages, available, ids, lengths, MAX_LEN: tl.constexpr,
               PAGE_SIZE: tl.constexpr, WIDTH: tl.constexpr):
    col = tl.arange(0, WIDTH)
    last = tl.minimum(tl.maximum(tl.load(logical + col) * 4 + 3, 0), MAX_LEN - 1)
    page = tl.load(pages + last // PAGE_SIZE)
    length = tl.minimum(tl.load(available), WIDTH)
    slot = page * (PAGE_SIZE // 4) + (last % PAGE_SIZE) // 4
    tl.store(ids + col, tl.where(col < length, slot, -1))
    tl.store(lengths, length)


def single_row_c4_indices(logical, pages, available, max_len):
    # Both the sorted top-k result and the physical page row are dense in columns.
    ids = torch.empty_like(logical, dtype=torch.int32)
    lengths = torch.empty_like(available)
    _translate[(1,)](logical, pages, available, ids, lengths, max_len, PAGE, 512)
    return ids, lengths
