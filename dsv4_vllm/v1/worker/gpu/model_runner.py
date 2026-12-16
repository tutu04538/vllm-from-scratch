"""MRV2 GPUModelRunner mirroring `vllm/v1/worker/gpu/model_runner.py`.

Features:
- Persistent `RequestState` decoupled from per-step `InputBatch`
- Staged `BlockTables` + DeepSeek-V4 physical window pools (with deferred retirement for DSpark)
- Decode CUDA Graph buckets (`CUDAGraphManager`) with zero-overhead greedy inside graph
- Non-zero temperature sampling (`SamplingMetadata` + FlashInfer `Sampler`) post-graph using static `hidden`
- Zero-barrier MRV2 async lookahead (`previous_rows` GPU-to-GPU token copy)
"""

from __future__ import annotations

import torch

from ....config.vllm import VllmConfig
from ....distributed.parallel_state import get_tp_group
from ....model_executor.models.deepseek_v4 import (
    AttentionMetadata,
    C4AuxStreams,
    DeepseekV4ForCausalLM,
)
from ...sample import Sampler, SamplingMetadata
from .block_table import BlockTables
from .cudagraph_utils import CUDAGraphManager
from .input_batch import InputBatch, InputBuffers
from .states import RequestState


class GPUModelRunner:
    """MRV2 GPU execution runner for DeepSeek-V4."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: DeepseekV4ForCausalLM,
        device: torch.device,
    ) -> None:
        assert model.kv_pool is not None, "Call model.allocate_kv_caches() before GPUModelRunner"
        self.vllm_config = vllm_config
        self.model = model
        self.device = device
        self.comp_cfg = vllm_config.compilation_config
        self.spec_cfg = vllm_config.speculative_config

        sc = vllm_config.scheduler_config
        self.max_requests = sc.max_num_seqs
        self.max_tokens = max(sc.max_num_batched_tokens, self.max_requests)
        self.defer_retirement = False
        self.draft_hook = None

        self.shared_expert_stream = (
            torch.cuda.Stream(device) if self.comp_cfg.parallel_shared_experts else None
        )
        self.tbo_stream = (
            torch.cuda.Stream(device) if vllm_config.parallel_config.enable_tbo else None
        )
        self.c4_streams = C4AuxStreams(device) if self.comp_cfg.c4_aux_streams else None

        self.block_tables = BlockTables(model.kv_pool.config, self.max_requests, model.max_len, device)
        self.buffers = InputBuffers(self.max_tokens, device)
        self.request_state = RequestState(
            self.max_requests, device, is_tp_leader=get_tp_group().is_first_rank
        )
        self.sampler = Sampler()

        dspark_k = (
            self.spec_cfg.num_speculative_tokens if self.spec_cfg.method == "dspark" else 0
        )
        dspark_mb = (
            self.spec_cfg.max_batch_per_replica if self.spec_cfg.method == "dspark" else 0
        )
        self.cudagraph = CUDAGraphManager(
            self.comp_cfg.cudagraph_capture_sizes,
            self.max_requests,
            self.max_tokens,
            device,
            dspark_candidates=dspark_k,
            dspark_max_batch=dspark_mb,
        )

        # Static buffers preserved across CUDA Graph replays
        self.hidden = torch.empty(
            (self.cudagraph.max_captured_size, vllm_config.model_config.hidden_size),
            device=device,
            dtype=torch.bfloat16,
        )
        self._last_hidden: torch.Tensor | None = None
        self._stoch_idx_pin = torch.empty(
            self.max_tokens, dtype=torch.long, pin_memory=True
        )
        self._sample_rows_pin = torch.empty(
            self.max_tokens, dtype=torch.long, pin_memory=True
        )
        self.sampled = torch.empty(self.max_tokens, device=device, dtype=torch.long)
        pc = vllm_config.parallel_config
        first_moe = next((l.mlp.experts for l in model.model.layers if hasattr(l, "mlp")), None)
        self.supports_unequal_dp_eager = bool(
            pc.enable_fp8_comm
            and pc.enable_prefill_a2a
            and pc.sequence_parallel
            and first_moe is not None
            and hasattr(first_moe.experts, "apply_fp8")
        )

    def _build_attention_metadata(
        self,
        start: int,
        end: int,
        long_index: bool,
        *,
        decode: bool,
        allow_aux_streams: bool = True,
        force_prefill_a2a: bool = False,
    ) -> AttentionMetadata:
        b = self.buffers
        c = self.comp_cfg
        n = end - start
        owners = b.owners[start:end]
        return AttentionMetadata(
            positions=b.positions[start:end],
            group_tables=self.block_tables.rows(owners),
            valid_mask=~b.is_padding[start:end],
            max_len=self.model.max_len,
            long_index=long_index and self.model.max_len >= 2052,
            compress_scratch=b.compress_scratch[start:end],
            c4_streams=(
                self.c4_streams
                if (allow_aux_streams and n <= c.c4_aux_max_rows)
                else None
            ),
            shared_expert_stream=(
                self.shared_expert_stream
                if (allow_aux_streams and decode and n <= c.shared_max_rows)
                else None
            ),
            fuse_c4_page_indices=decode and c.fuse_c4_page_indices and n <= c.c4_max_rows,
            group_ep_all_gather=decode and c.group_ep_all_gather and n <= c.ep_gather_max_rows,
            force_prefill_a2a=force_prefill_a2a,
        )

    def _use_tbo(self, n: int, *, decode: bool) -> bool:
        pc = self.vllm_config.parallel_config
        return (
            self.tbo_stream is not None
            and decode
            and self.draft_hook is None
            and n >= pc.tbo_decode_token_threshold
            and n % (2 * max(1, get_tp_group().world_size)) == 0
        )

    def _execute_graph_body(
        self,
        n: int,
        long_index: bool,
        sample_rows: list[int] | None = None,
        *,
        decode: bool = True,
        force_prefill_a2a: bool = False,
    ) -> None:
        if self._use_tbo(n, decode=decode):
            assert self.tbo_stream is not None
            half = n // 2
            meta_a = self._build_attention_metadata(
                0, half, long_index, decode=True, allow_aux_streams=False
            )
            meta_b = self._build_attention_metadata(
                half, n, long_index, decode=True, allow_aux_streams=False
            )
            hidden = self.model.forward_tbo(
                self.buffers.input_ids[:half],
                meta_a,
                self.buffers.input_ids[half:n],
                meta_b,
                self.tbo_stream,
            )
        else:
            meta = self._build_attention_metadata(
                0, n, long_index, decode=decode, force_prefill_a2a=force_prefill_a2a
            )
            hidden = self.model.forward(
                self.buffers.input_ids[:n], meta, draft_hook=self.draft_hook
            )
        if decode and n <= self.hidden.size(0):
            self.hidden[:n].copy_(hidden)
            self._last_hidden = None
        else:
            self._last_hidden = hidden

        if sample_rows is None:
            self.sampled[:n].copy_(self.model.greedy(hidden))
        elif sample_rows:
            k_sr = len(sample_rows)
            self._sample_rows_pin[:k_sr].copy_(torch.tensor(sample_rows, dtype=torch.long))
            index = self._sample_rows_pin[:k_sr].to(self.device, non_blocking=True)
            self.sampled.index_copy_(
                0, index, self.model.greedy(hidden.index_select(0, index))
            )

    @torch.inference_mode()
    def capture_model(self, sizes: tuple[int, ...] | None = None) -> None:
        if not self.comp_cfg.use_cudagraph:
            return
        self.buffers.input_ids.zero_()
        self.buffers.positions.zero_()
        self.buffers.owners.zero_()
        self.buffers.is_padding.fill_(True)
        self.cudagraph.capture_all(self._execute_graph_body, sizes=sizes)

    def last_hidden(self, active: int) -> torch.Tensor:
        if self._last_hidden is not None:
            return self._last_hidden[:active]
        return self.hidden[:active]

    @torch.inference_mode()
    def execute_step(
        self,
        batch: InputBatch,
        *,
        allow_graph: bool = True,
        sampling_metadata: SamplingMetadata | None = None,
    ) -> tuple[torch.Tensor, dict]:
        active = len(batch.ids)
        if (
            not (active == len(batch.positions) == len(batch.owners) <= batch.global_rows <= self.max_tokens)
            or batch.global_rows < 1
        ):
            raise ValueError("invalid active row count or runner capacity")

        chosen = self.cudagraph.match_bucket(
            batch.global_rows, decode=batch.decode, allow_graph=allow_graph
        )
        n = chosen if chosen is not None else batch.global_rows
        self.buffers.prepare_step(
            batch.ids,
            batch.positions,
            batch.owners,
            n,
            self.sampled,
            previous_rows=batch.previous_rows,
        )

        if chosen is None:
            reason = (
                "prefill_or_mixed"
                if not batch.decode
                else ("disabled" if not allow_graph else "uncaptured")
            )
            self.cudagraph.eager[reason] += 1
            self._execute_graph_body(
                n,
                max(batch.positions, default=0) >= 2051,
                batch.sample_rows,
                decode=batch.decode,
                force_prefill_a2a=batch.force_prefill_a2a,
            )
        else:
            self._last_hidden = None
            self.cudagraph.graphs[chosen].replay()
            self.cudagraph.replays[chosen] += 1
            reason = None

        if sampling_metadata is not None and sampling_metadata.has_stochastic:
            rows_idx = sorted(sampling_metadata.stochastic_rows)
            h_src = self._last_hidden if self._last_hidden is not None else self.hidden
            params_list = [sampling_metadata.stochastic_rows[r][0] for r in rows_idx]
            gens = [sampling_metadata.stochastic_rows[r][1] for r in rows_idx]
            # Fast path (zero H2D copy -> preserves 100% AsyncScheduler CUDA Graph overlap!):
            if len(rows_idx) == active and rows_idx[0] == 0 and rows_idx[-1] == active - 1:
                logits = self.model.compute_logits(h_src[:active])
                tok = self.sampler(logits, params_list, gens, tp_group=get_tp_group())
                self.sampled[:active].copy_(tok)
            else:
                pin_idx = self._stoch_idx_pin[: len(rows_idx)]
                pin_idx.copy_(torch.tensor(rows_idx, dtype=torch.long))
                index = pin_idx.to(self.device, non_blocking=True)
                logits = self.model.compute_logits(h_src.index_select(0, index))
                tok = self.sampler(logits, params_list, gens, tp_group=get_tp_group())
                self.sampled.index_copy_(0, index, tok)


        return self.sampled[:active], {
            "active": active,
            "global_rows": batch.global_rows,
            "bucket": chosen,
            "padding": n - active,
            "fallback": reason,
        }

    @torch.inference_mode()
    def execute_prepared_decode(
        self,
        active: int,
        global_rows: int,
        *,
        allow_graph: bool = True,
        max_pos_hint: int = 2052,
    ) -> tuple[torch.Tensor, dict]:
        """Execute a decode step whose `self.buffers` were already populated on GPU."""
        chosen = self.cudagraph.match_bucket(
            global_rows, decode=True, allow_graph=allow_graph
        )
        n = chosen if chosen is not None else global_rows
        if chosen is None:
            reason = "disabled" if not allow_graph else "uncaptured"
            self.cudagraph.eager[reason] += 1
            self._execute_graph_body(
                n,
                max_pos_hint >= 2051,
                None,
                decode=True,
            )
        else:
            self._last_hidden = None
            self.cudagraph.graphs[chosen].replay()
            self.cudagraph.replays[chosen] += 1
            reason = None
        return self.sampled[:active], {
            "active": active,
            "global_rows": global_rows,
            "bucket": chosen,
            "padding": n - active,
            "fallback": reason,
        }

    def close(self) -> None:
        self.cudagraph.close()
