"""Request state object mirroring `vllm/v1/request.py`."""

from __future__ import annotations

from array import array
from enum import Enum
import hashlib

from ..sampling_params import SamplingParams

_HASH_SEED = b"dsv4_vllm_apc_v1"


class RequestStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED_STOPPED = "stop"
    FINISHED_LENGTH_CAPPED = "length"
    FINISHED_ABORTED = "aborted"

    def is_finished(self) -> bool:
        return self in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_ABORTED,
        )


class Request:
    """Mutable scheduler-side state for one active generation request."""

    def __init__(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams,
    ) -> None:
        self.request_id = request_id
        self.sampling_params = sampling_params
        self.prompt_token_ids = list(prompt_token_ids)
        self.all_token_ids = list(prompt_token_ids)
        self.num_prompt_tokens = len(prompt_token_ids)
        self.max_tokens = sampling_params.max_tokens
        self.stop_ids = sampling_params.all_stop_token_ids

        self.status = RequestStatus.WAITING
        self.num_computed_tokens = 0
        self.num_in_flight_tokens = 0
        self.num_stale_output_tokens = 0
        self.num_output_placeholders = 0
        self.is_prefill_chunk = False
        self.spec_token_ids: list[int] = []
        self.finish_reason: str | None = None

        # Lazily extended chained prefix hashes at `block_size` (256-token) boundaries.
        self._block_hashes: list[bytes] = []
        self._block_hash_size: int = 0

    @property
    def num_tokens(self) -> int:
        return len(self.all_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return self.num_tokens - self.num_prompt_tokens

    @property
    def num_tokens_with_spec(self) -> int:
        return self.num_tokens + len(self.spec_token_ids)

    def get_block_hashes(
        self, block_size: int = 256, max_tokens: int | None = None
    ) -> list[bytes]:
        """Return chained 128-bit blake2b prefix hashes for every full `block_size` chunk."""
        if self._block_hash_size != block_size:
            self._block_hashes.clear()
            self._block_hash_size = block_size
        limit = (
            len(self.all_token_ids)
            if max_tokens is None
            else min(len(self.all_token_ids), max_tokens)
        )
        target_chunks = limit // block_size
        if target_chunks > len(self._block_hashes):
            prev = self._block_hashes[-1] if self._block_hashes else _HASH_SEED
            for idx in range(len(self._block_hashes), target_chunks):
                chunk = self.all_token_ids[idx * block_size : (idx + 1) * block_size]
                h = hashlib.blake2b(digest_size=16)
                h.update(prev)
                h.update(array("I", (t & 0xFFFFFFFF for t in chunk)).tobytes())
                prev = h.digest()
                self._block_hashes.append(prev)
        return self._block_hashes[:target_chunks]

    def reset_for_preemption(self) -> None:
        self.status = RequestStatus.PREEMPTED
        self.num_computed_tokens = 0
        self.num_output_placeholders = 0
        # Mirror upstream vLLM `Scheduler._preempt_request`: preserve `num_in_flight_tokens`
        # so in-flight GPU steps drain both counters in lockstep inside `update_from_output`.
        self.num_stale_output_tokens = self.num_in_flight_tokens
        self.is_prefill_chunk = False
        self.spec_token_ids = []
