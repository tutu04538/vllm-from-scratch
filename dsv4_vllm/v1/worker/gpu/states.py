"""Pure MRV2 RequestState mirroring `vllm/v1/worker/gpu/states.py` 1:1.

Owns ONLY per-request sequence/token state (sampling metadata lives in `SamplingStates`):
- `all_token_ids`: UVA-backed `StagedWriteTensor((max_num_reqs+1, max_model_len), int32)`.
- `prefill_len`: `UvaBackedTensor` holding the prompt/prefill boundary per slot.
- `num_computed_tokens`: GPU-resident `StagedWriteTensor` + optimistic CPU mirrors
  `num_computed_tokens_np` and `num_computed_prefill_tokens`.
- `last_sampled_tokens_gpu` & `draft_tokens_gpu`: GPU-resident decode/spec state.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from .buffer_utils import StagedWriteTensor, UvaBackedTensor


class RequestState:
    """Persistent GPU-worker-side sequence state table (1:1 vLLM MRV2)."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_spec_tokens: int,
        device: torch.device,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.max_spec_tokens = max(1, max_spec_tokens)
        self.device = device

        # Index 0 is permanently reserved for CUDA Graph / Eager padding rows.
        self.free_indices: deque[int] = deque(range(1, max_num_reqs + 1))
        self.req_id_to_index: dict[str, int] = {}
        self.index_to_req_id: dict[int, str] = {}

        rows = max_num_reqs + 1
        # UVA-backed prompt token matrix (zero GPU VRAM overhead).
        self.all_token_ids = StagedWriteTensor(
            (rows, max_model_len),
            dtype=torch.int32,
            device=device,
            uva_instead_of_gpu=True,
        )
        # Prompt/prefill length per request index (UVA-backed for GPU boundary checks).
        self.prefill_len = UvaBackedTensor(rows, dtype=torch.int32, device=device)
        self._prefill_len_dirty = False

        # Computed token count: GPU StagedWriteTensor + optimistic CPU mirrors.
        self.num_computed_tokens = StagedWriteTensor(
            rows, dtype=torch.int64, device=device
        )
        self.num_computed_tokens_np = np.zeros(rows, dtype=np.int32)
        self.num_computed_prefill_tokens = np.zeros(rows, dtype=np.int32)

        # GPU-resident decode & speculative state (indexed by req_index in 1..max_num_reqs).
        self.last_sampled_tokens_gpu = torch.zeros(rows, dtype=torch.int32, device=device)
        self.draft_tokens_gpu = torch.zeros(
            (rows, self.max_spec_tokens), dtype=torch.int32, device=device
        )

    @property
    def num_reqs(self) -> int:
        return len(self.req_id_to_index)

    def add_request(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        num_computed_tokens: int = 0,
    ) -> int:
        req_idx = self.req_id_to_index.get(req_id)
        if req_idx is None:
            if not self.free_indices:
                raise RuntimeError("RequestState index pool exhausted")
            req_idx = self.free_indices.popleft()
            self.req_id_to_index[req_id] = req_idx
            self.index_to_req_id[req_idx] = req_id

        prefill_len = len(prompt_token_ids)
        self.all_token_ids.stage_write(req_idx, 0, prompt_token_ids)
        self.prefill_len.np[req_idx] = prefill_len
        self._prefill_len_dirty = True
        self.num_computed_tokens.stage_write_elem(req_idx, int(num_computed_tokens))
        self.num_computed_tokens_np[req_idx] = int(num_computed_tokens)
        self.num_computed_prefill_tokens[req_idx] = min(int(num_computed_tokens), prefill_len)
        return req_idx

    def apply_staged_writes(self) -> None:
        self.all_token_ids.apply_write()
        self.num_computed_tokens.apply_write()
        if self._prefill_len_dirty:
            self.prefill_len.copy_to_uva()
            self._prefill_len_dirty = False

    def remove_request(self, req_id: str) -> int | None:
        req_idx = self.req_id_to_index.pop(req_id, None)
        if req_idx is not None:
            self.index_to_req_id.pop(req_idx, None)
            self.prefill_len.np[req_idx] = 0
            self.num_computed_tokens_np[req_idx] = 0
            self.num_computed_prefill_tokens[req_idx] = 0
            self._prefill_len_dirty = True
            self.free_indices.appendleft(req_idx)
        return req_idx

    def get_index(self, req_id: str) -> int:
        return self.req_id_to_index[req_id]
