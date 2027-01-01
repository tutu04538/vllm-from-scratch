"""DSparkSpeculator mirroring `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py`.

Clean separation of concerns (1:1 upstream MRV2):
- `DSparkDraftModel` (`dspark_model.py`) is the pure neural model (weights + 128-token ring KV
  cache + `precompute_and_store_context_kv` + `propose_greedy_all_width`).
- `DSparkSpeculator` (this module, aliased as `DSparkProposer`) owns the runtime execution:
  dual CUDA Graphs (`observe_graphs` + `propose_graphs`), committed context-KV observation
  from `InputBatch` + `aux_hidden_states`, adaptive-K depth policy, and DP-padded `propose()`.
"""

from __future__ import annotations

from bisect import bisect_left

import torch

from ...config.compilation import DEFAULT_CAPTURE_SIZES
from ...config.speculative import SpeculativeConfig, select_dspark_k
from ..sample.rejection_sampler import _onehot_rejection_gpu_uniform
from ..worker.gpu.input_batch import InputBatch
from ..worker.gpu.states import RequestState
from .dspark_model import DSparkDraftModel


def _draft_buckets(limit: int, candidates: tuple[int, ...]) -> tuple[int, ...]:
    base = [s for s in candidates if s <= limit]
    if limit not in base:
        base.append(limit)
    return tuple(sorted(set(base)))


class DSparkSpeculator:
    """MRV2 DSpark runtime speculator attached to `GPUModelRunner`."""

    def __init__(
        self,
        draft_model: DSparkDraftModel,
        spec_config: SpeculativeConfig,
    ) -> None:
        self.draft = draft_model
        self.spec_config = spec_config
        self.graph_rows = max(DEFAULT_CAPTURE_SIZES)
        self.shared_expert_stream: torch.cuda.Stream | None = None
        self._aux_hidden_buf: torch.Tensor | None = None

        # Dual CUDA Graph registries (observe + unified greedy propose)
        self.observe_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.observe_inputs: dict[int, torch.Tensor] = {}
        self.observe_sizes: tuple[int, ...] = ()
        self._observe_pad_slots_gpu: torch.Tensor | None = None

        self.propose_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.propose_inputs: dict[int, torch.Tensor] = {}
        self.propose_outputs: dict[int, torch.Tensor] = {}
        self.propose_sizes: tuple[int, ...] = ()

    @property
    def max_batch(self) -> int:
        return self.draft.max_batch

    @property
    def max_candidates(self) -> int:
        return self.draft.width if self.spec_config.adaptive_k else self.draft.candidates

    @property
    def target_layers(self) -> tuple[int, ...]:
        return self.draft.target_layers

    def select_num_candidates(self, active_reqs: int) -> int:
        """Select speculative depth K based on current replica batch size."""
        return select_dspark_k(
            active_reqs, self.max_candidates, self.spec_config.adaptive_k, self.graph_rows
        )

    @torch.inference_mode()
    def capture_graphs(
        self,
        aux_hidden_buf: torch.Tensor | None = None,
        *,
        pool=None,
        shared_expert_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Capture dual CUDA Graphs: observe (context KV update) and unified greedy propose."""
        self.shared_expert_stream = shared_expert_stream
        self._aux_hidden_buf = aux_hidden_buf
        device = self.draft.device

        if aux_hidden_buf is not None:
            max_obs = min(self.draft.window, (self.draft.width + 1) * self.draft.max_batch)
            self.observe_sizes = _draft_buckets(
                max_obs, (self.draft.candidates + 1, 8, 16, 32, 64, 128)
            )
            self._observe_pad_slots_gpu = torch.arange(
                self.observe_sizes[-1], dtype=torch.long, device=device
            )
            for bucket in sorted(self.observe_sizes, reverse=True):
                buf = torch.zeros((3, bucket), device=device, dtype=torch.long)
                buf[2] = torch.arange(bucket, device=device, dtype=torch.long)
                self.draft.precompute_and_store_context_kv(aux_hidden_buf, *buf.unbind())
                torch.cuda.synchronize(device)
                g = torch.cuda.CUDAGraph()
                ctx = torch.cuda.graph(g, pool=pool) if pool is not None else torch.cuda.graph(g)
                with ctx:
                    self.draft.precompute_and_store_context_kv(aux_hidden_buf, *buf.unbind())
                self.observe_inputs[bucket] = buf
                self.observe_graphs[bucket] = g

        self.propose_sizes = _draft_buckets(self.draft.max_batch, (1, 2, 4, 8, 16, 32))
        for bucket in sorted(self.propose_sizes, reverse=True):
            buf = torch.zeros((3, bucket), device=device, dtype=torch.long)
            self.draft.propose_greedy_all_width(
                *buf.unbind(), shared_expert_stream=shared_expert_stream
            )
            torch.cuda.synchronize(device)
            g = torch.cuda.CUDAGraph()
            ctx = torch.cuda.graph(g, pool=pool) if pool is not None else torch.cuda.graph(g)
            with ctx:
                out = self.draft.propose_greedy_all_width(
                    *buf.unbind(), shared_expert_stream=shared_expert_stream
                )
            self.propose_inputs[bucket] = buf
            self.propose_outputs[bucket] = out
            self.propose_graphs[bucket] = g

    def release_graphs(self) -> None:
        for g in list(self.propose_graphs.values()) + list(self.observe_graphs.values()):
            g.reset()
        self.propose_graphs.clear()
        self.propose_inputs.clear()
        self.propose_outputs.clear()
        self.propose_sizes = ()
        self.observe_graphs.clear()
        self.observe_inputs.clear()
        self.observe_sizes = ()

    def _observe_gpu(
        self,
        aux_hidden_states: torch.Tensor,
        idx_gpu: torch.Tensor,
        pos_gpu: torch.Tensor,
        slot_gpu: torch.Tensor,
    ) -> None:
        """Zero-CPU-sync draft KV update directly from GPU tensors (chunks via observe_graphs)."""
        n = int(idx_gpu.numel())
        if n == 0:
            return
        can_replay = (
            bool(self.observe_sizes)
            and self._aux_hidden_buf is not None
            and aux_hidden_states.data_ptr() == self._aux_hidden_buf.data_ptr()
        )
        if can_replay:
            max_b = self.observe_sizes[-1]
            assert self._observe_pad_slots_gpu is not None
            off = 0
            while off < n:
                chunk = min(max_b, n - off)
                at = bisect_left(self.observe_sizes, chunk)
                bucket = self.observe_sizes[at]
                buf = self.observe_inputs[bucket]
                buf[0, :chunk].copy_(idx_gpu[off : off + chunk])
                buf[1, :chunk].copy_(pos_gpu[off : off + chunk])
                buf[2, :chunk].copy_(slot_gpu[off : off + chunk])
                if chunk < bucket:
                    buf[0, chunk:bucket].zero_()
                    buf[1, chunk:bucket].zero_()
                    buf[2, chunk:bucket].copy_(self._observe_pad_slots_gpu[chunk:bucket])
                self.observe_graphs[bucket].replay()
                off += chunk
        else:
            self.draft.precompute_and_store_context_kv(
                aux_hidden_states, idx_gpu, pos_gpu, slot_gpu
            )

    def _run_propose_graph(
        self,
        owners: torch.Tensor,
        anchors: torch.Tensor,
        positions: torch.Tensor,
        *,
        k_next: int,
    ) -> torch.Tensor:
        k = min(k_next, self.draft.width)
        n = int(owners.size(0))
        at = bisect_left(self.propose_sizes, n) if self.propose_sizes else -1
        if 0 <= at < len(self.propose_sizes):
            bucket = self.propose_sizes[at]
            buf = self.propose_inputs[bucket]
            if n < bucket:
                buf.zero_()
            for dest, src in zip(buf.unbind(), (owners, anchors, positions)):
                dest[:n].copy_(src)
            self.propose_graphs[bucket].replay()
            return self.propose_outputs[bucket][:n, :k]
        return self.draft.propose_greedy_all_width(
            owners, anchors, positions, shared_expert_stream=self.shared_expert_stream
        )[:, :k]

    def _observe_batch(
        self,
        input_batch: InputBatch,
        aux_hidden_states: torch.Tensor,
        num_sampled: torch.Tensor,
    ) -> None:
        """Observe all committed prefill tail rows and accepted decode rows into ring draft KV."""
        device = self.draft.device
        win = self.draft.window
        b = input_batch.num_reqs
        if b == 0:
            return

        q_starts = input_batch.query_start_loc_np
        is_prefill_np = input_batch.is_prefilling_np

        # 1) Prefill tail observation (last `window` tokens per prefill chunk, zero CPU lists).
        if input_batch.has_prefill:
            pf_idx_parts: list[torch.Tensor] = []
            for i in range(b):
                if bool(is_prefill_np[i]):
                    q_s, q_e = int(q_starts[i]), int(q_starts[i + 1])
                    cnt = q_e - q_s
                    if cnt > 0:
                        keep = min(cnt, win)
                        pf_idx_parts.append(
                            torch.arange(q_e - keep, q_e, dtype=torch.long, device=device)
                        )
            if pf_idx_parts:
                pf_idx = torch.cat(pf_idx_parts) if len(pf_idx_parts) > 1 else pf_idx_parts[0]
                pf_pos = input_batch.positions.index_select(0, pf_idx)
                pf_own = input_batch.owners.index_select(0, pf_idx)
                pf_slot = pf_own * win + (pf_pos % win)
                self._observe_gpu(aux_hidden_states, pf_idx, pf_pos, pf_slot)

        # 2) Decode/verify committed rows observation.
        k_per_req = (
            input_batch.num_draft_tokens_per_req
            if input_batch.num_draft_tokens_per_req is not None
            else [0] * b
        )
        k0 = int(k_per_req[0])
        uniform_decode = (not input_batch.has_prefill) and all(
            int(k_per_req[i]) == k0 for i in range(b)
        )
        if uniform_decode:
            stride = k0 + 1
            active = b * stride
            base_pos = input_batch.positions[:active].view(b, stride)[:, 0]
            j_offs = torch.arange(stride, device=device, dtype=torch.long)
            commit_mask = j_offs.unsqueeze(0) < num_sampled.unsqueeze(1)
            obs_idx = torch.arange(active, device=device, dtype=torch.long)
            obs_pos = (base_pos.unsqueeze(1) + j_offs.unsqueeze(0)).reshape(-1)
            real_slots = (
                input_batch.idx_mapping.unsqueeze(1) * win + (obs_pos.view(b, stride) % win)
            ).reshape(-1)
            pad_slots = obs_idx % win
            obs_slot = torch.where(commit_mask.reshape(-1), real_slots, pad_slots)
            self._observe_gpu(aux_hidden_states, obs_idx, obs_pos, obs_slot)
            return

        dec_obs_indices: list[torch.Tensor] = []
        dec_obs_positions: list[torch.Tensor] = []
        dec_obs_slots: list[torch.Tensor] = []
        for i in range(b):
            if bool(is_prefill_np[i]):
                continue
            q_s = int(q_starts[i])
            stride_i = int(k_per_req[i]) + 1
            slot_i = int(input_batch.idx_mapping_np[i])
            base_p = input_batch.positions[q_s]
            j_offs = torch.arange(stride_i, device=device, dtype=torch.long)
            cmask = j_offs < num_sampled[i]
            o_idx = torch.arange(q_s, q_s + stride_i, device=device, dtype=torch.long)
            o_pos = base_p + j_offs
            real_s = slot_i * win + (o_pos % win)
            pad_s = (torch.arange(stride_i, device=device, dtype=torch.long) + i * stride_i) % win
            dec_obs_indices.append(o_idx)
            dec_obs_positions.append(o_pos)
            dec_obs_slots.append(torch.where(cmask, real_s, pad_s))

        if dec_obs_indices:
            self._observe_gpu(
                aux_hidden_states,
                torch.cat(dec_obs_indices),
                torch.cat(dec_obs_positions),
                torch.cat(dec_obs_slots),
            )

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        aux_hidden_states: torch.Tensor,
        num_sampled: torch.Tensor,
        req_states: RequestState,
        *,
        width: int,
        k_next: int,
    ) -> tuple[list[str], torch.Tensor]:
        """Observe committed context KV + propose next draft tokens into `req_states.draft_tokens_gpu`."""
        device = self.draft.device
        self._observe_batch(input_batch, aux_hidden_states, num_sampled)

        is_final = (~input_batch.is_prefilling_np) | (
            (input_batch.num_computed_prefill_tokens_np + input_batch.num_scheduled_tokens)
            >= input_batch.prefill_len_np
        )
        if bool(is_final.all()):
            final_req_ids = input_batch.req_ids
            final_slots = input_batch.idx_mapping
        else:
            final_pos = [i for i, ok in enumerate(is_final) if ok]
            if not final_pos:
                self.propose_dummy(width=width, k_next=k_next, device=device)
                return [], torch.empty((0, 0), dtype=torch.long, device=device)
            final_req_ids = [input_batch.req_ids[i] for i in final_pos]
            final_slots = input_batch.idx_mapping.index_select(
                0, torch.tensor(final_pos, dtype=torch.long, device=device)
            )

        b = int(final_slots.size(0))
        if width <= 0 or k_next <= 0:
            return final_req_ids, torch.empty((b, 0), dtype=torch.long, device=device)

        new_pos_gpu = req_states.num_computed_tokens.gpu.index_select(0, final_slots)
        bonus_tok_gpu = req_states.last_sampled_tokens_gpu.index_select(0, final_slots).to(
            torch.long
        )
        if width > b:
            own_p = torch.zeros(width, dtype=torch.long, device=device)
            bon_p = torch.zeros(width, dtype=torch.long, device=device)
            pos_p = torch.zeros(width, dtype=torch.long, device=device)
            own_p[:b].copy_(final_slots)
            bon_p[:b].copy_(bonus_tok_gpu)
            pos_p[:b].copy_(new_pos_gpu)
        else:
            own_p, bon_p, pos_p = final_slots, bonus_tok_gpu, new_pos_gpu

        next_draft_gpu = self._run_propose_graph(own_p, bon_p, pos_p, k_next=k_next)[:b].clone()
        req_states.draft_tokens_gpu[final_slots, :k_next] = next_draft_gpu.to(torch.int32)
        return final_req_ids, next_draft_gpu

    @torch.inference_mode()
    def propose_dummy(
        self,
        *,
        width: int,
        k_next: int,
        device: torch.device,
    ) -> None:
        """Participate in EP8 draft propose collectives when this DP rank has 0 draft reqs."""
        if width > 0 and k_next > 0:
            zeros = torch.zeros(width, dtype=torch.long, device=device)
            _ = self._run_propose_graph(zeros, zeros, zeros, k_next=k_next)


# Backward-compatible alias
DSparkProposer = DSparkSpeculator

__all__ = ["DSparkProposer", "DSparkSpeculator", "_onehot_rejection_gpu_uniform"]
