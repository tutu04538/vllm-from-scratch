"""V1 AsyncScheduler mirroring `vllm/v1/core/sched/async_scheduler.py` 1:1.

Eliminates CPU->GPU scheduling bubbles for BOTH non-speculative AND DSpark
speculative decoding (including mixed prefill+decode batches!) via unified
placeholder accounting:
- `_update_after_schedule`: increments `num_output_placeholders` by `1 + cur_num_spec`
  and sets `req.spec_token_ids = [-1] * num_spec_tokens_to_schedule` (GPU worker fills
  the real bonus & draft tokens directly on GPU with zero CPU sync).
- `_update_request_with_output`: decrements `num_output_placeholders` by the resolved
  slot count `1 + num_spec` (preserving the exact invariant
  `num_tokens + num_output_placeholders == num_computed_tokens + 1` regardless of
  how many draft tokens were accepted or rejected).
"""

from __future__ import annotations

from ....config.scheduler import SchedulerConfig
from ...request import Request, RequestStatus
from ..kv_cache_coordinator import KVCacheManager
from .output import SchedulerOutput
from .scheduler import Scheduler


class AsyncScheduler(Scheduler):
    """V1 AsyncScheduler (1:1 mirror of `vllm/v1/core/sched/async_scheduler.py`)."""

    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        kv_cache_manager: KVCacheManager,
        max_model_len: int,
    ) -> None:
        super().__init__(scheduler_config, kv_cache_manager, max_model_len)
        self.async_scheduling = True
        self._spec_token_placeholders: list[int] = []

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        self._spec_token_placeholders = (
            [-1] * scheduler_output.num_spec_tokens_to_schedule
            if scheduler_output.num_spec_tokens_to_schedule > 0
            else []
        )
        for req_id in scheduler_output.num_scheduled_tokens:
            req = self.requests[req_id]
            if req.is_prefill_chunk:
                continue
            cur_num_spec = len(spec_decode_tokens.get(req_id, ()))
            req.num_output_placeholders += self.num_sampled_tokens_per_step + cur_num_spec
            # Placeholders for the next step's drafts (real values stay on GPU in MRV2).
            req.spec_token_ids = self._spec_token_placeholders

    def _update_request_with_output(
        self,
        req: Request,
        new_token_ids: list[int],
        num_spec: int,
        *,
        is_stale: bool = False,
    ) -> tuple[list[int], RequestStatus | None]:
        status_before_update = req.status
        committed, finish_status = super()._update_request_with_output(
            req, new_token_ids, num_spec, is_stale=is_stale
        )
        if not is_stale:
            # All `1 + num_spec` optimistic slots from that step have resolved
            # (accepted tokens appended + rejected tokens subtracted from num_computed_tokens).
            resolved = self.num_sampled_tokens_per_step + num_spec
            req.num_output_placeholders = max(0, req.num_output_placeholders - resolved)
            assert req.num_output_placeholders >= 0

        # Mirror upstream vLLM `AsyncScheduler._update_request_with_output`:
        # Cache newly finalized decode blocks once real tokens replace placeholders.
        if (
            not is_stale
            and status_before_update == RequestStatus.RUNNING
            and self.kv_cache_manager.enable_caching
        ):
            self.kv_cache_manager.cache_blocks(
                req, max(0, req.num_computed_tokens - req.num_output_placeholders)
            )
        return committed, finish_status
