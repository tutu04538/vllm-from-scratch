"""Physical KV cache geometry for DeepSeek-V4 hybrid attention (SWA + C4 + C128).

Used by both `LayerKVCache` allocation and Phase 2's vLLM V1 `HybridKVCacheCoordinator`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

PAGE = 64
SWA_WINDOW = 128
STATE_PAGE = 8
HISTORY_PAGE = 256
DEFAULT_PREFILL_TOKEN_BUDGET = 2048


@dataclass(frozen=True)
class CacheLayout:
    blocks: int
    max_requests: int
    max_len: int
    max_batch_tokens: int = DEFAULT_PREFILL_TOKEN_BUDGET

    def __post_init__(self) -> None:
        if (
            self.max_requests < 1
            or self.max_len < 1
            or self.max_batch_tokens < 1
            or not 2 <= self.blocks <= self.max_blocks
        ):
            raise ValueError("invalid DeepSeek-V4 cache capacity")

    @property
    def swa_pages(self) -> int:
        # At most 2 complete history pages + 1 boundary page per active request,
        # plus overflow from multi-token chunks in the active step.
        return min(
            self.blocks,
            1 + 3 * self.max_requests + ceil(self.max_batch_tokens / PAGE),
        )

    @property
    def c4_state_pages(self) -> int:
        return self.state_pages(2)

    @property
    def c128_state_pages(self) -> int:
        return self.state_pages(16)

    def state_pages(self, per_request: int) -> int:
        by_history = (self.blocks - 1) * (PAGE // STATE_PAGE)
        by_window = per_request * self.max_requests + ceil(
            self.max_batch_tokens / STATE_PAGE
        )
        return 1 + min(by_history, by_window)

    @property
    def history_pages(self) -> int:
        usable = self.blocks - 1
        return 1 + min(usable, (usable + 3 * self.max_requests) // 4)

    def sizes(self, ratios: list[int]) -> dict[str, int]:
        c4 = ratios.count(4)
        c128 = ratios.count(128)
        return {
            "swa": self.swa_pages * PAGE * 584 * len(ratios),
            "c4_kv": ceil(self.blocks / 4) * 64 * 584 * c4,
            "c128_kv": self.history_pages * 2 * 584 * c128,
            "indexer": self.history_pages * 64 * 132 * c4,
            "c4_compressor": self.c4_state_pages * STATE_PAGE * 2048 * 4 * c4,
            "indexer_compressor": self.c4_state_pages * STATE_PAGE * 512 * 4 * c4,
            "c128_compressor": self.c128_state_pages * STATE_PAGE * 1024 * 4 * c128,
        }

    @property
    def max_blocks(self) -> int:
        return self.max_requests * ceil(self.max_len / PAGE) + 1
