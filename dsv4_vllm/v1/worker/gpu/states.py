"""MRV2 RequestState persistent table mirroring `vllm/v1/worker/gpu/states.py`.

Decouples persistent per-request metadata (slot index `1..max_requests`,
`SamplingParams`, seeded `torch.Generator`, logical block snapshot, DSpark draft
probs) from per-step `InputBatch` execution buffers so requests entering/leaving
never trigger CPU-side row-shuffling of large tensors.
"""

from __future__ import annotations

from collections import deque

import torch

from ....sampling_params import SamplingParams


class RequestState:
    """Persistent GPU-worker-side state table for active requests."""

    def __init__(
        self, max_num_reqs: int, device: torch.device, *, is_tp_leader: bool
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.device = device
        self.is_tp_leader = is_tp_leader
        # Slot 0 is permanently reserved for CUDA Graph padding rows.
        self.free_slots: deque[int] = deque(range(1, max_num_reqs + 1))
        self.req_id_to_slot: dict[str, int] = {}
        self.block_ids: dict[str, tuple[int, ...]] = {}
        self.sampling_params: dict[str, SamplingParams] = {}
        self.generators: dict[str, torch.Generator | None] = {}
        self.draft_probs: dict[str, torch.Tensor] = {}

    def add_request(
        self,
        req_id: str,
        sampling_params: SamplingParams,
        block_ids: tuple[int, ...],
    ) -> int:
        slot = self.req_id_to_slot.get(req_id)
        if slot is None:
            if not self.free_slots:
                raise RuntimeError("RequestState slot pool exhausted")
            slot = self.free_slots.popleft()
            self.req_id_to_slot[req_id] = slot
        self.block_ids[req_id] = block_ids
        self.sampling_params[req_id] = sampling_params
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
            self.free_slots.appendleft(slot)
        self.block_ids.pop(req_id, None)
        self.sampling_params.pop(req_id, None)
        self.generators.pop(req_id, None)
        self.draft_probs.pop(req_id, None)
        return slot

    def get_slot(self, req_id: str) -> int:
        return self.req_id_to_slot[req_id]
