"""Incremental UTF-8-safe detokenizer and stop-string filter.

Mirrors `vllm/v1/engine/detokenizer.py` with O(1)-per-step sliding-prefix
decoding so multi-byte UTF-8 / CJK / emoji never emit U+FFFD replacement chars.
"""

from __future__ import annotations

from tokenizers import Tokenizer


class IncrementalDetokenizer:
    """O(1)-per-step UTF-8-safe incremental detokenizer using a sliding prefix."""

    def __init__(self, tokenizer: Tokenizer, *, skip_special_tokens: bool = True) -> None:
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.token_ids: list[int] = []
        self.prefix_offset = 0
        self.read_offset = 0

    def append(self, new_ids: list[int], *, final: bool = False) -> str:
        if not new_ids and not final:
            return ""
        self.token_ids.extend(new_ids)
        total = len(self.token_ids)
        if total == self.read_offset:
            return ""

        prefix = (
            self.tokenizer.decode(
                self.token_ids[self.prefix_offset : self.read_offset],
                skip_special_tokens=self.skip_special_tokens,
            )
            if self.read_offset > self.prefix_offset
            else ""
        )
        full = self.tokenizer.decode(
            self.token_ids[self.prefix_offset : total],
            skip_special_tokens=self.skip_special_tokens,
        )
        if not final and full.endswith("�"):
            return ""

        if full.startswith(prefix):
            delta = full[len(prefix) :]
            old_read = self.read_offset
            self.read_offset = total
            if delta:
                self.prefix_offset = old_read
            return delta

        prev_all = self.tokenizer.decode(
            self.token_ids[: self.read_offset],
            skip_special_tokens=self.skip_special_tokens,
        )
        full_all = self.tokenizer.decode(
            self.token_ids, skip_special_tokens=self.skip_special_tokens
        )
        if not final and full_all.endswith("�"):
            return ""
        old_read = self.read_offset
        self.read_offset = total
        if full_all.startswith(prev_all):
            delta = full_all[len(prev_all) :]
            if delta:
                self.prefix_offset = old_read
            return delta
        self.prefix_offset = old_read
        return full_all


class StopStringFilter:
    """Buffers the minimum tail needed to suppress stop strings during streaming."""

    def __init__(self, stop_strings: list[str], *, include_stop: bool = False) -> None:
        self.stops = [s for s in stop_strings if s]
        self.include_stop = include_stop
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.pending = ""

    def feed(self, text: str, *, final: bool = False) -> tuple[str, bool]:
        if not self.stops:
            return text, False
        self.pending += text
        earliest_pos = None
        earliest_stop = None
        for s in self.stops:
            idx = self.pending.find(s)
            if idx != -1 and (earliest_pos is None or idx < earliest_pos):
                earliest_pos = idx
                earliest_stop = s
        if earliest_pos is not None:
            end = earliest_pos + (len(earliest_stop) if self.include_stop else 0)
            emit = self.pending[:end]
            self.pending = ""
            return emit, True
        if final:
            emit = self.pending
            self.pending = ""
            return emit, False
        keep = self.max_len - 1
        if keep <= 0 or len(self.pending) <= keep:
            return "", False
        emit = self.pending[:-keep]
        self.pending = self.pending[-keep:]
        return emit, False
