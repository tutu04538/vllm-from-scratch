"""SamplingStates mirroring `vllm/v1/worker/gpu/sample/states.py` 1:1.

Holds per-request sampling parameters indexed by `req_index` (`1..max_num_reqs`),
decoupled cleanly from `RequestState` sequence/token state.
"""

from __future__ import annotations

import torch

from ...sampling_params import SamplingParams
from ..worker.gpu.buffer_utils import UvaBackedTensor

_NO_SEED = -1


class SamplingStates:
    """GPU/UVA-backed per-request sampling state table owned by `Sampler`."""

    def __init__(
        self,
        max_num_reqs: int,
        device: torch.device,
        *,
        is_tp_leader: bool,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.device = device
        del is_tp_leader  # legacy constructor, identical tables on all ranks

        rows = max_num_reqs + 1
        self.temperature = UvaBackedTensor(rows, dtype=torch.float64, device=device)
        self.top_p = UvaBackedTensor(rows, dtype=torch.float64, device=device)
        self.top_k = UvaBackedTensor(rows, dtype=torch.int32, device=device)
        self.min_p = UvaBackedTensor(rows, dtype=torch.float64, device=device)
        self.seeds = UvaBackedTensor(rows, dtype=torch.int64, device=device)
        self.top_p.np.fill(1.0)
        self.top_k.np.fill(-1)
        self.seeds.np.fill(_NO_SEED)
        self._dirty = True

        # Standalone sampler calls without a scheduler have identical admission
        # ordering on all TP peers. The engine normally supplies a resolved key.
        self._admissions = 0

    def add_request(
        self, req_index: int, sampling_params: SamplingParams, rng_seed: int | None = None
    ) -> None:
        p = sampling_params
        self.temperature.np[req_index] = 0.0 if p.is_greedy else p.temperature
        self.top_p.np[req_index] = 1.0 if p.is_greedy else p.top_p
        self.top_k.np[req_index] = -1 if p.is_greedy else p.top_k
        self.min_p.np[req_index] = 0.0 if p.is_greedy else p.min_p
        key = p.seed if p.seed is not None else rng_seed
        if key is None:
            self._admissions += 1
            key = -self._admissions
        # Preserve all 64 Philox key bits in a signed tensor.
        self.seeds.np[req_index] = (int(key) + (1 << 63)) % (1 << 64) - (1 << 63)
        self._dirty = True

    def remove_request(self, req_index: int) -> None:
        self.temperature.np[req_index] = 0.0
        self.top_p.np[req_index] = 1.0
        self.top_k.np[req_index] = -1
        self.min_p.np[req_index] = 0.0
        self.seeds.np[req_index] = _NO_SEED
        self._dirty = True

    def apply_staged_writes(self) -> None:
        if not self._dirty:
            return
        self.temperature.copy_to_uva()
        self.top_p.copy_to_uva()
        self.top_k.copy_to_uva()
        self.min_p.copy_to_uva()
        self.seeds.copy_to_uva()
        self._dirty = False
