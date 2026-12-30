"""ForwardContext mirroring `vllm/forward_context.py`.

Decouples per-step `AttentionMetadata` from model `forward(input_ids, positions)` signatures
while remaining 100% zero-overhead during CUDA Graph capture and replay.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


@dataclass
class ForwardContext:
    attn_metadata: Any = None


_forward_context: ForwardContext | None = None


def get_forward_context() -> ForwardContext:
    assert _forward_context is not None, (
        "Forward context is not set. Wrap model forward with `set_forward_context(attn_metadata)`."
    )
    return _forward_context


@contextmanager
def set_forward_context(attn_metadata: Any) -> Iterator[ForwardContext]:
    global _forward_context
    prev = _forward_context
    ctx = ForwardContext(attn_metadata=attn_metadata)
    _forward_context = ctx
    try:
        yield ctx
    finally:
        _forward_context = prev
