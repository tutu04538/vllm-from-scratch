"""Persistent MRV2 RequestState mirroring `vllm/v1/worker/gpu/states.py`.

Maintains per-request slot assignments, prompt tokens, sampling parameters,
and GPU-resident async decode/spec state (`num_computed_tokens_gpu`,
`last_sampled_tokens_gpu`, `draft_tokens_gpu`) so consecutive `AsyncScheduler`
steps launch with ZERO CPU synchronization for both non-DSpark and DSpark
(including mixed prefill + decode batches!).
"""

from __future__ import annotations

from collections import deque

import torch

from ....sampling_params import SamplingParams


class RequestState:
    """Persistent GPU-worker-side state table for active requests."""

    def __init__(
        self,
        max_num_reqs: int,
        max_spec_tokens: int,
        device: torch.device,
        *,
        is_tp_leader: bool,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.max_spec_tokens = max(1, max_spec_tokens)
        self.device = device
        self.is_tp_leader = is_tp_leader

        # Slot 0 is permanently reserved for CUDA Graph / Eager padding rows.
        self.free_slots: deque[int] = deque(range(1, max_num_reqs + 1))
        self.req_id_to_slot: dict[str, int] = {}
        self.slot_to_req_id: dict[int, str] = {}

        # CPU metadata (transferred once on add_request).
        self.prompt_token_ids: dict[str, list[int]] = {}
        self.prompt_len: dict[str, int] = {}
        self.sampling_params: dict[str, SamplingParams] = {}
        self.generators: dict[str, torch.Generator | None] = {}
        # True once a request's final prefill chunk has been sampled on GPU:
        # its true committed position, bonus token, and draft tokens live on GPU.
        self.has_gpu_decode_state: dict[str, bool] = {}

        # GPU-resident MRV2 async tensors (indexed by slot in 1..max_num_reqs).
        rows = max_num_reqs + 1
        self.num_computed_tokens_gpu = torch.zeros(rows, dtype=torch.int64, device=device)
        self.last_sampled_tokens_gpu = torch.zeros(rows, dtype=torch.int32, device=device)
        self.draft_tokens_gpu = torch.zeros(
            (rows, self.max_spec_tokens), dtype=torch.int32, device=device
        )

    def add_request(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams,
        num_computed_tokens: int = 0,
    ) -> int:
        slot = self.req_id_to_slot.get(req_id)
        if slot is None:
            if not self.free_slots:
                raise RuntimeError("RequestState slot pool exhausted")
            slot = self.free_slots.popleft()
            self.req_id_to_slot[req_id] = slot
            self.slot_to_req_id[slot] = req_id

        self.prompt_token_ids[req_id] = list(prompt_token_ids)
        self.prompt_len[req_id] = len(prompt_token_ids)
        self.sampling_params[req_id] = sampling_params
        self.has_gpu_decode_state[req_id] = False
        self.num_computed_tokens_gpu[slot].fill_(int(num_computed_tokens))

        if sampling_params.seed is not None and self.is_tp_leader:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(sampling_params.seed))
            self.generators[req_id] = gen
        else:
            self.generators[req_id] = None
        return slot

    def remove_request(self, req_id: str) -> int | None:
        slot = self.req_id_to_slot.pop(req_id, None)
        if slot is not None:
            self.slot_to_req_id.pop(slot, None)
            self.free_slots.appendleft(slot)
        self.prompt_token_ids.pop(req_id, None)
        self.prompt_len.pop(req_id, None)
        self.sampling_params.pop(req_id, None)
        self.generators.pop(req_id, None)
        self.has_gpu_decode_state.pop(req_id, None)
        return slot

    def get_slot(self, req_id: str) -> int:
        return self.req_id_to_slot[req_id]
