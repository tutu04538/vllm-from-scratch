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
        self.is_tp_leader = is_tp_leader

        rows = max_num_reqs + 1
        self.temperature = UvaBackedTensor(rows, dtype=torch.float32, device=device)
        self.top_p = UvaBackedTensor(rows, dtype=torch.float32, device=device)
        self.top_k = UvaBackedTensor(rows, dtype=torch.int32, device=device)
        self.min_p = UvaBackedTensor(rows, dtype=torch.float32, device=device)
        self.seeds = UvaBackedTensor(rows, dtype=torch.int64, device=device)
        self.top_p.np.fill(1.0)
        self.top_k.np.fill(-1)
        self.seeds.np.fill(_NO_SEED)
        self._dirty = True

        # Fast Python views indexed by req_index for uniform-batch fast-path checks & seeded RNGs.
        self.params_by_idx: list[SamplingParams | None] = [None] * rows
        self.generators_by_idx: list[torch.Generator | None] = [None] * rows

    def add_request(self, req_index: int, sampling_params: SamplingParams) -> None:
        self.temperature.np[req_index] = float(sampling_params.temperature)
        self.top_p.np[req_index] = float(sampling_params.top_p)
        self.top_k.np[req_index] = int(sampling_params.top_k)
        self.min_p.np[req_index] = float(sampling_params.min_p)
        self.seeds.np[req_index] = (
            int(sampling_params.seed) if sampling_params.seed is not None else _NO_SEED
        )
        self._dirty = True
        self.params_by_idx[req_index] = sampling_params
        if sampling_params.seed is not None and self.is_tp_leader:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(sampling_params.seed))
            self.generators_by_idx[req_index] = gen
        else:
            self.generators_by_idx[req_index] = None

    def remove_request(self, req_index: int) -> None:
        self.temperature.np[req_index] = 0.0
        self.top_p.np[req_index] = 1.0
        self.top_k.np[req_index] = -1
        self.min_p.np[req_index] = 0.0
        self.seeds.np[req_index] = _NO_SEED
        self._dirty = True
        self.params_by_idx[req_index] = None
        self.generators_by_idx[req_index] = None

    def apply_staged_writes(self) -> None:
        if not self._dirty:
            return
        self.temperature.copy_to_uva()
        self.top_p.copy_to_uva()
        self.top_k.copy_to_uva()
        self.min_p.copy_to_uva()
        self.seeds.copy_to_uva()
        self._dirty = False
