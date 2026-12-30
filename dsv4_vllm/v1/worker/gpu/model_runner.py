"""MRV2 GPUModelRunner mirroring `vllm/v1/worker/gpu/model_runner.py` 1:1.

Lifecycle (exact vLLM V1 MRV2 split):
1. `execute_model(scheduler_output, dummy_run=False)`:
   - `finish_requests` -> `add_requests` -> `update_requests` -> `apply_staged_writes`
   - `gather_batch_req_state()` -> `BatchReqState` (sorted decode/spec -> prefill)
   - `dispatch_cg_and_sync_dp()` (single 2-rank CPU Gloo sync across DP pairs)
   - `prepare_inputs()` -> `InputBatch` (single Triton kernel fills step buffers + seq_lens + logits_indices)
   - `prepare_attn()` -> `AttentionMetadata` bound via `set_forward_context()`
   - Target forward (CUDA Graph replay OR Eager with Prefill TBO + asymmetric FP8-A2A)
   - Stores `ExecuteModelState(input_batch, batch_desc, hidden_states, aux_hidden_states)` and returns `None`.
2. `sample_tokens(grammar_output=None)`:
   - Step 1: `sample()` -> `Sampler` or `RejectionSampler` -> `SamplerOutput`
   - Step 2: `_launch_async_output()` immediately on dedicated `output_copy_stream`
   - Step 3: `postprocess_sampled()` -> single fused Triton `post_update()`
   - Step 4: `speculator.propose()` (DSpark context KV observe + unified single-graph propose)
   - Returns `AsyncOutput` (async mode) or `ModelRunnerOutput` (sync mode).
3. `execute_dummy_batch()`:
   - Participates in `dispatch_cg_and_sync_dp()` + `_execute_dummy_forward()` when peer DP has work.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ....config.vllm import VllmConfig
from ....distributed.parallel_state import get_tp_group
from ....forward_context import set_forward_context
from ....kernels.fused_rejection_sample import (
    tp_gumbel_onehot_rejection_from_local_logits,
    tp_gumbel_sample_from_local_logits,
)
from ....model_executor.models.deepseek_v4 import (
    AttentionMetadata,
    C4AuxStreams,
    DeepseekV4ForCausalLM,
)
from ...core.sched.output import ModelRunnerOutput, SchedulerOutput
from ...sample import RejectionSampler, Sampler, SamplerOutput
from ...spec_decode.dspark_proposer import DSparkSpeculator
from .async_utils import AsyncOutput
from .block_table import BlockTables
from .cudagraph_utils import CUDAGraphManager
from .dp_utils import BatchExecutionDescriptor, dispatch_cg_and_sync_dp
from .input_batch import (
    BatchReqState,
    ExecuteModelState,
    InputBatch,
    InputBuffers,
    get_num_sampled_and_rejected,
    post_update,
    sort_batch_req_ids,
)
from .states import RequestState

# C4 compressed KV dense window is 512 blocks (= 2048 tokens); seq_len >= 2052 triggers DSA indexer.
_C4_INDEXER_SEQ_LEN_THRESHOLD = 512 * 4 + 4


class GPUModelRunner:
    """MRV2 GPU execution runner for DeepSeek-V4 (1:1 aligned with vLLM 0.28.0)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: DeepseekV4ForCausalLM,
        device: torch.device,
        *,
        proposer: DSparkSpeculator | None = None,
    ) -> None:
        assert model.kv_pool is not None, "Call model.allocate_kv_caches() before GPUModelRunner"
        self.vllm_config = vllm_config
        self.model = model
        self.device = device
        self.comp_cfg = vllm_config.compilation_config
        self.spec_cfg = vllm_config.speculative_config
        self.speculator: DSparkSpeculator | None = proposer
        self.proposer = proposer  # alias for compatibility

        sc = vllm_config.scheduler_config
        self.async_scheduling = bool(sc.async_scheduling)
        self.max_requests = sc.max_num_seqs
        self.max_tokens = max(sc.max_num_batched_tokens, self.max_requests)

        self.main_stream = torch.cuda.current_stream(device)
        self.output_copy_stream = torch.cuda.Stream(device)
        self.shared_expert_stream = (
            torch.cuda.Stream(device) if self.comp_cfg.parallel_shared_experts else None
        )
        self.tbo_stream = (
            torch.cuda.Stream(device)
            if (
                vllm_config.parallel_config.enable_tbo
                or get_tp_group().world_size > 1
                or vllm_config.parallel_config.enable_expert_parallel
            )
            else None
        )
        self.c4_streams = C4AuxStreams(device) if self.comp_cfg.c4_aux_streams else None

        dspark_k = (
            (
                max(4, self.spec_cfg.num_speculative_tokens)
                if self.spec_cfg.adaptive_k
                else self.spec_cfg.num_speculative_tokens
            )
            if self.speculator is not None
            else 0
        )
        dspark_mb = self.speculator.max_batch if self.speculator is not None else 0
        self.max_spec_tokens = dspark_k
        self.decode_query_len = 1 + dspark_k

        # Explicit target aux hidden state capture for DSpark (mirrors upstream SupportsEagle3).
        self.use_aux_hidden_states = self.speculator is not None
        if self.speculator is not None:
            self.model.set_aux_hidden_state_layers(
                self.speculator.target_layers, self.max_tokens
            )

        self.block_tables = BlockTables(
            model.kv_pool.config, self.max_requests, model.max_len, device
        )
        self.input_buffers = InputBuffers(self.max_tokens, self.max_requests, device)
        self.buffers = self.input_buffers  # alias for compatibility
        self.req_states = RequestState(
            self.max_requests,
            max_model_len=model.max_len,
            max_spec_tokens=max(1, dspark_k),
            device=device,
        )
        self.sampler = Sampler(
            self.max_requests,
            device,
            is_tp_leader=get_tp_group().is_first_rank,
        )
        self.rejection_sampler = RejectionSampler()

        self.cudagraph = CUDAGraphManager(
            self.comp_cfg.cudagraph_capture_sizes,
            self.max_requests,
            self.max_tokens,
            device,
            dspark_candidates=dspark_k,
            dspark_max_batch=dspark_mb,
        )

        # Static buffers preserved across CUDA Graph replays.
        self.hidden = torch.empty(
            (self.cudagraph.max_captured_size, vllm_config.model_config.hidden_size),
            device=device,
            dtype=torch.bfloat16,
        )
        self._last_hidden: torch.Tensor | None = None
        self._last_aux_hidden: torch.Tensor | None = None
        self.local_logits = torch.empty(
            (self.cudagraph.max_captured_size, model.lm_head.shard_size),
            device=device,
            dtype=torch.bfloat16,
        )
        self._last_local_logits: torch.Tensor | None = None
        self._local_logits_valid: bool = False
        self.sampled = torch.empty(self.max_tokens, device=device, dtype=torch.long)

        # 4-slot pinned host ring for zero-malloc AsyncOutput D2H (safe for batch_queue_size=2).
        max_emit = max(1, dspark_k + 1)
        self._out_slot = 0
        self._host_sampled = [
            torch.empty((self.max_requests, max_emit), dtype=torch.long, pin_memory=True)
            for _ in range(4)
        ]
        self._host_num_sampled = [
            torch.empty(self.max_requests, dtype=torch.long, pin_memory=True)
            for _ in range(4)
        ]
        self._execute_model_state: ExecuteModelState | None = None

        pc = vllm_config.parallel_config
        first_moe = next(
            (l.mlp.experts for l in model.model.layers if hasattr(l, "mlp")), None
        )
        self.supports_unequal_dp_eager = bool(
            pc.enable_fp8_comm
            and pc.enable_prefill_a2a
            and pc.sequence_parallel
            and first_moe is not None
            and hasattr(first_moe.experts, "apply_fp8")
        )

    # ------------------------------------------------------------------
    # Attention metadata & CUDA Graph / Eager forward body
    # ------------------------------------------------------------------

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
        b = self.input_buffers
        c = self.comp_cfg
        n = end - start
        owners = b.owners[start:end]
        return AttentionMetadata(
            positions=b.positions[start:end],
            group_tables=self.block_tables.rows(owners),
            valid_mask=~b.is_padding[start:end],
            max_len=self.model.max_len,
            long_index=long_index and self.model.max_len >= _C4_INDEXER_SEQ_LEN_THRESHOLD,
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
            fuse_c4_page_indices=c.fuse_c4_page_indices,
            group_ep_all_gather=(
                decode and c.group_ep_all_gather and n <= c.ep_gather_max_rows
            ),
            force_prefill_a2a=force_prefill_a2a,
        )

    def prepare_attn(
        self,
        input_batch: InputBatch,
        batch_desc: BatchExecutionDescriptor,
    ) -> AttentionMetadata | None:
        """Build per-step `AttentionMetadata` for eager non-TBO forwards (upstream `prepare_attn`)."""
        if batch_desc.use_cudagraph or batch_desc.use_prefill_tbo:
            return None
        if self._use_tbo(batch_desc.num_tokens, decode=batch_desc.decode_mode):
            return None
        return self._build_attention_metadata(
            0,
            batch_desc.num_tokens,
            input_batch.max_seq_len_upper_bound >= _C4_INDEXER_SEQ_LEN_THRESHOLD,
            decode=batch_desc.decode_mode,
            force_prefill_a2a=batch_desc.unequal_dp_eager,
        )

    def _use_tbo(self, n: int, *, decode: bool) -> bool:
        pc = self.vllm_config.parallel_config
        return (
            pc.enable_tbo
            and self.tbo_stream is not None
            and decode
            and not self.use_aux_hidden_states
            and n >= pc.tbo_decode_token_threshold
            and n % (2 * max(1, get_tp_group().world_size)) == 0
        )

    def _execute_graph_body(
        self,
        n: int,
        long_index: bool,
        *,
        decode: bool = True,
        force_prefill_a2a: bool = False,
        use_prefill_tbo: bool = False,
        attn_metadata: AttentionMetadata | None = None,
        return_aux_hidden: bool | None = None,
    ) -> None:
        capture_aux = (
            self.use_aux_hidden_states
            if return_aux_hidden is None
            else bool(return_aux_hidden and self.use_aux_hidden_states)
        )
        if self._use_tbo(n, decode=decode):
            assert self.tbo_stream is not None
            half = n // 2
            meta_a = self._build_attention_metadata(
                0, half, long_index, decode=True, allow_aux_streams=False
            )
            meta_b = self._build_attention_metadata(
                half, n, long_index, decode=True, allow_aux_streams=False
            )
            out = self.model.forward_tbo(
                self.input_buffers.input_ids[:half],
                meta_a,
                self.input_buffers.input_ids[half:n],
                meta_b,
                self.tbo_stream,
                return_aux_hidden=capture_aux,
            )
        elif use_prefill_tbo and (not decode) and self.tbo_stream is not None:
            tp_w = max(1, get_tp_group().world_size)
            half = ((n // 2) // tp_w) * tp_w
            meta_a = self._build_attention_metadata(
                0,
                half,
                long_index,
                decode=False,
                allow_aux_streams=False,
                force_prefill_a2a=force_prefill_a2a,
            )
            meta_b = self._build_attention_metadata(
                half,
                n,
                long_index,
                decode=False,
                allow_aux_streams=False,
                force_prefill_a2a=force_prefill_a2a,
            )
            out = self.model.forward_tbo(
                self.input_buffers.input_ids[:half],
                meta_a,
                self.input_buffers.input_ids[half:n],
                meta_b,
                self.tbo_stream,
                return_aux_hidden=capture_aux,
            )
        else:
            meta = (
                attn_metadata
                if attn_metadata is not None
                else self._build_attention_metadata(
                    0, n, long_index, decode=decode, force_prefill_a2a=force_prefill_a2a
                )
            )
            with set_forward_context(meta):
                out = self.model(
                    self.input_buffers.input_ids[:n],
                    self.input_buffers.positions[:n],
                    return_aux_hidden=capture_aux,
                )

        if capture_aux:
            assert isinstance(out, tuple)
            hidden, aux_hidden = out
            self._last_aux_hidden = aux_hidden
        else:
            assert isinstance(out, torch.Tensor)
            hidden = out
            self._last_aux_hidden = None

        if decode and n <= self.hidden.size(0):
            self.hidden[:n].copy_(hidden)
            self._last_hidden = None
        else:
            self._last_hidden = hidden

        if decode:
            self._local_logits_valid = True
            if n <= self.local_logits.size(0):
                torch.mm(hidden, self.model.lm_head.weight.T, out=self.local_logits[:n])
                self._last_local_logits = None
                self.sampled[:n].copy_(
                    self.model.lm_head.greedy_from_shard(self.local_logits[:n])
                )
            else:
                local_l = torch.mm(hidden, self.model.lm_head.weight.T)
                self._last_local_logits = local_l
                self.sampled[:n].copy_(self.model.lm_head.greedy_from_shard(local_l))
        else:
            # Eager Prefill / Mixed: defer lm_head & greedy/stochastic sampling to `sample()`.
            self._last_local_logits = None
            self._local_logits_valid = False

    def last_hidden(self, n: int) -> torch.Tensor:
        if self._last_hidden is not None:
            return self._last_hidden[:n]
        return self.hidden[:n]

    def last_local_logits(self, n: int) -> torch.Tensor | None:
        if not self._local_logits_valid:
            return None
        if self._last_local_logits is not None:
            return self._last_local_logits[:n]
        if n <= self.local_logits.size(0):
            return self.local_logits[:n]
        return None

    # ------------------------------------------------------------------
    # Warmup & CUDA Graph capture
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def warmup_deepgemm_eager_buckets(self) -> None:
        from ....model_executor.layers.linear import FP8BlockLinear, FP8GroupedEinsum

        max_m = int(self.vllm_config.scheduler_config.max_num_batched_tokens)
        if max_m <= 128:
            return
        tp_sz = max(1, get_tp_group().world_size)
        eager_buckets = (4, 8, 16, 32, 64, 128, 256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048)
        m_full = {
            ((min(m, max_m) + tp_sz - 1) // tp_sz) * tp_sz
            for m in (*eager_buckets, max_m)
            if m <= max_m
        }
        m_half = {m // 2 for m in m_full if m >= 16 and m % (2 * tp_sz) == 0}
        m_all = m_full | m_half
        m_sp = {max(1, m // tp_sz) for m in m_all} if tp_sz > 1 else set()
        buckets = sorted(m_all | m_sp)
        ein_buckets = sorted(m_all)
        if not buckets:
            return

        seen_lin: dict[tuple[int, int], FP8BlockLinear] = {}
        seen_ein: dict[tuple[int, int, int], FP8GroupedEinsum] = {}
        for mod in self.model.modules():
            if isinstance(mod, FP8BlockLinear):
                key = (mod.out_features, mod.in_features)
                if key not in seen_lin and mod._dg_weight is not None:
                    seen_lin[key] = mod
            elif isinstance(mod, FP8GroupedEinsum):
                if mod._dg_weight is not None:
                    w = mod._dg_weight[0]
                    key_e = (int(w.shape[0]), int(w.shape[1]), int(w.shape[2]))
                    if key_e not in seen_ein:
                        seen_ein[key_e] = mod

        for (_n_out, k_in), mod in seen_lin.items():
            for m in buckets:
                x = torch.zeros((m, k_in), dtype=torch.bfloat16, device=self.device)
                _ = mod(x, partial_output=True)
        for (g, d, r), mod in seen_ein.items():
            import deep_gemm

            for m in ein_buckets:
                a_q = torch.zeros((m, g, r), dtype=torch.float8_e4m3fn, device=self.device)
                a_sf = deep_gemm.transform_sf_into_required_layout(
                    sf=torch.ones((g, m, r // 128), dtype=torch.float32, device=self.device),
                    mn=m,
                    k=r,
                    recipe=(1, 1, 128),
                    num_groups=g,
                    is_sfa=True,
                ).transpose(0, 1)
                out = torch.empty((m, g, d), dtype=torch.bfloat16, device=self.device)
                mod((a_q, a_sf), out)
        import deep_gemm

        num_sms = deep_gemm.get_num_sms()
        for m in ein_buckets:
            lens = torch.full((m, 1), 64, dtype=torch.int32, device=self.device)
            _ = deep_gemm.get_paged_mqa_logits_metadata(lens, 64, num_sms)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def _warmup_fused_rejection_kernels(self) -> None:
        tp = get_tp_group()
        lm = self.model.lm_head
        shard_start = lm.tp_rank * lm.shard_size
        vocab_size = lm.num_embeddings
        for r in (1, 2, 4, 8, 16, 32, 64):
            if r <= self.local_logits.size(0):
                for top_p_w in (1.0, 0.95):
                    _ = tp_gumbel_sample_from_local_logits(
                        self.local_logits[:r],
                        temperature=0.6,
                        shard_start=shard_start,
                        vocab_size=vocab_size,
                        seed=5,
                        tp_group=tp,
                        top_p=top_p_w,
                    )
        if self.speculator is not None and self.max_spec_tokens > 0:
            for k in sorted({3, self.max_spec_tokens}):
                for b in (1, 2, 4, 8, 16):
                    rows = b * (k + 1)
                    if rows <= self.local_logits.size(0):
                        draft_w = torch.zeros((b, k), dtype=torch.long, device=self.device)
                        for top_p_w in (1.0, 0.95):
                            _ = tp_gumbel_onehot_rejection_from_local_logits(
                                self.local_logits[:rows],
                                draft_w,
                                temperature=0.6,
                                shard_start=shard_start,
                                vocab_size=vocab_size,
                                seed=5,
                                tp_group=tp,
                                top_p=top_p_w,
                            )
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def capture_model(self, sizes: tuple[int, ...] | None = None) -> None:
        if not self.comp_cfg.use_cudagraph:
            return
        # Pre-warm MRV2 Triton kernels (_apply_write, _prepare_inputs, _get_num_sampled_and_rejected, _post_update).
        self.req_states.all_token_ids.stage_write(0, 0, [0, 0])
        self.req_states.num_computed_tokens.stage_write_elem(0, 0)
        self.req_states.prefill_len.np[0] = 2
        self.req_states._prefill_len_dirty = True
        self.req_states.apply_staged_writes()
        self.sampler.apply_staged_writes()
        self.block_tables.append_block_ids(
            0, tuple((0,) for _ in self.block_tables.tables), overwrite=True
        )
        self.block_tables.apply_staged_writes()

        idx_u = self.input_buffers.copy_idx_mapping_uva(np.array([0], dtype=np.intp))
        qsl_u = self.input_buffers.copy_query_start_loc_uva(np.array([0, 1], dtype=np.int32))
        cnl_u = self.input_buffers.copy_cu_num_logits_uva(np.array([0, 1], dtype=np.int32))

        seq_lens, _ = self.input_buffers.prepare_inputs_gpu(
            idx_mapping=idx_u,
            query_start_loc=qsl_u,
            cu_num_logits=cnl_u,
            active_tokens=1,
            padded_tokens=1,
            total_num_logits=1,
            all_token_ids_uva=self.req_states.all_token_ids.gpu,
            prefill_len_uva=self.req_states.prefill_len.gpu,
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            draft_tokens_gpu=self.req_states.draft_tokens_gpu,
        )
        ns, nr = get_num_sampled_and_rejected(
            self.input_buffers.ones_reqs[:1],
            seq_lens,
            cnl_u,
            idx_u,
            self.req_states.prefill_len.gpu,
        )
        post_update(
            idx_u,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens_gpu,
            self.input_buffers.zeros_reqs[:1].unsqueeze(1),
            ns,
            nr,
            qsl_u,
        )
        # Reset padding index 0 cleanly after warmup.
        self.req_states.prefill_len.np[0] = 0
        self.req_states.prefill_len.copy_to_uva()
        self.req_states.num_computed_tokens.gpu[0] = 0
        self.req_states.last_sampled_tokens_gpu[0] = 0
        self.input_buffers.prepare_dummy(self.max_tokens)

        self.cudagraph.capture_all(self._execute_graph_body, sizes=sizes)
        self.warmup_deepgemm_eager_buckets()
        self._warmup_fused_rejection_kernels()
        if self.speculator is not None:
            self.speculator.capture_graphs(
                self.model.model._aux_hidden_buf,
                pool=self.cudagraph.pool,
                shared_expert_stream=self.shared_expert_stream,
            )

    # ------------------------------------------------------------------
    # MRV2 RequestState, SamplingStates & BlockTables delta updates
    # ------------------------------------------------------------------

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        to_remove = scheduler_output.finished_req_ids
        if scheduler_output.preempted_req_ids:
            to_remove = to_remove.union(scheduler_output.preempted_req_ids)
        for req_id in to_remove:
            req_idx = self.req_states.remove_request(req_id)
            if req_idx is not None:
                self.block_tables.release_owner(req_idx)
                self.sampler.remove_request(req_idx)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req in scheduler_output.scheduled_new_reqs:
            req_idx = self.req_states.add_request(
                new_req.req_id,
                new_req.prompt_token_ids,
                num_computed_tokens=new_req.num_computed_tokens,
            )
            self.sampler.add_request(req_idx, new_req.sampling_params)
            self.block_tables.append_block_ids(req_idx, new_req.block_ids, overwrite=True)

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        cached = scheduler_output.scheduled_cached_reqs
        num_computed_np = self.req_states.num_computed_tokens_np
        for req_id, num_computed in cached.num_computed_tokens.items():
            req_idx = self.req_states.get_index(req_id)
            num_computed_np[req_idx] = num_computed
            block_ids = cached.new_block_ids.get(req_id)
            if block_ids is not None:
                self.block_tables.append_block_ids(req_idx, block_ids, overwrite=False)
        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len.np,
            out=self.req_states.num_computed_prefill_tokens,
        )

    # ------------------------------------------------------------------
    # MRV2 gather_batch_req_state() & prepare_inputs() (1:1 upstream)
    # ------------------------------------------------------------------

    def gather_batch_req_state(
        self,
        scheduler_output: SchedulerOutput,
        dummy_run: bool,
    ) -> BatchReqState | None:
        """Gather sorted CPU request state for the scheduled batch (1:1 upstream)."""
        num_toks = scheduler_output.total_num_scheduled_tokens
        if dummy_run or num_toks == 0:
            return None

        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        req_ids = sort_batch_req_ids(num_tokens_per_req, draft_tokens, self.decode_query_len)
        num_reqs = len(req_ids)
        if num_reqs == 0:
            return None

        num_scheduled_tokens = np.fromiter(
            (num_tokens_per_req[rid] for rid in req_ids),
            dtype=np.int32,
            count=num_reqs,
        )
        idx_mapping_np = np.fromiter(
            (self.req_states.req_id_to_index[rid] for rid in req_ids),
            dtype=np.intp,
            count=num_reqs,
        )
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np

        return BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=bool(is_prefilling_np.any()),
        )

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
        batch_desc: BatchExecutionDescriptor,
    ) -> InputBatch:
        """Build `InputBatch` and launch single-pass `_prepare_inputs_kernel` (1:1 upstream)."""
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = batch_desc.num_tokens
        req_ids = batch_req_state.req_ids
        num_reqs = len(req_ids)
        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        idx_mapping = self.input_buffers.copy_idx_mapping_uva(idx_mapping_np)

        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        if not draft_tokens:
            total_num_draft_tokens = 0
            num_draft_tokens_per_req = None
            total_num_logits = num_reqs
            cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
        else:
            num_draft_tokens_per_req = np.fromiter(
                (len(draft_tokens.get(rid, ())) for rid in req_ids),
                dtype=np.int32,
                count=num_reqs,
            )
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            num_logits = num_draft_tokens_per_req + 1
            total_num_logits = int(num_logits.sum())
            cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
            cu_num_logits_np[0] = 0
            np.cumsum(num_logits, out=cu_num_logits_np[1:])
        cu_num_logits = self.input_buffers.copy_cu_num_logits_uva(cu_num_logits_np)

        query_start_loc_np = np.empty(num_reqs + 1, dtype=np.int32)
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1:])
        query_start_loc = self.input_buffers.copy_query_start_loc_uva(query_start_loc_np)

        seq_lens, logits_indices = self.input_buffers.prepare_inputs_gpu(
            idx_mapping=idx_mapping,
            query_start_loc=query_start_loc,
            cu_num_logits=cu_num_logits,
            active_tokens=num_tokens,
            padded_tokens=num_tokens_after_padding,
            total_num_logits=total_num_logits,
            all_token_ids_uva=self.req_states.all_token_ids.gpu,
            prefill_len_uva=self.req_states.prefill_len.gpu,
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            draft_tokens_gpu=self.req_states.draft_tokens_gpu,
        )

        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        seq_lens_cpu_upper_bound = torch.from_numpy(
            (num_computed_tokens_np + num_scheduled_tokens_np).astype(np.int32, copy=False)
        )

        return InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            num_scheduled_tokens=num_scheduled_tokens_np,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            owners=self.input_buffers.owners[:num_tokens_after_padding],
            is_padding=self.input_buffers.is_padding[:num_tokens_after_padding],
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
        )

    # ------------------------------------------------------------------
    # MRV2 execute_model() -> returns None when sample_tokens() should follow
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        *,
        dummy_run: bool = False,
        allow_graph: bool = True,
    ) -> ModelRunnerOutput | None:
        if not dummy_run:
            self.finish_requests(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            self.req_states.apply_staged_writes()
            self.sampler.apply_staged_writes()
            self.block_tables.apply_staged_writes()

        batch_req_state = self.gather_batch_req_state(scheduler_output, dummy_run)
        num_tokens = 0 if batch_req_state is None else batch_req_state.num_tokens
        is_decode = True if batch_req_state is None else (not batch_req_state.has_prefill)

        dspark_active = bool(
            (not dummy_run) and scheduler_output.dspark_active and self.speculator is not None
        )
        if dspark_active and batch_req_state is not None:
            is_final = (~batch_req_state.is_prefilling_np) | (
                (
                    batch_req_state.num_computed_prefill_tokens_np
                    + batch_req_state.num_scheduled_tokens
                )
                >= batch_req_state.prefill_len_np
            )
            dspark_draft_reqs = int(is_final.sum())
            dspark_k_next = scheduler_output.num_spec_tokens_to_schedule
        else:
            dspark_draft_reqs = 0
            dspark_k_next = 0

        batch_desc = dispatch_cg_and_sync_dp(
            self.cudagraph,
            num_tokens=num_tokens,
            is_decode=is_decode,
            allow_graph=(allow_graph and self.comp_cfg.use_cudagraph),
            dspark_active=dspark_active,
            dspark_draft_reqs=dspark_draft_reqs,
            dspark_k_next=dspark_k_next,
            max_tokens=self.max_tokens,
            supports_unequal_dp_eager=self.supports_unequal_dp_eager,
            has_tbo_stream=(self.tbo_stream is not None),
        )

        if batch_desc.num_tokens == 0:
            self._execute_model_state = None
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])

        if dummy_run or batch_req_state is None:
            self._execute_dummy_forward(batch_desc)
            self._execute_model_state = None
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])

        input_batch = self.prepare_inputs(scheduler_output, batch_req_state, batch_desc)
        attn_metadata = self.prepare_attn(input_batch, batch_desc)
        hidden_states, aux_hidden_states = self._run_target_forward(
            input_batch, batch_desc, attn_metadata=attn_metadata
        )

        self._execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            batch_desc=batch_desc,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            attn_metadata=attn_metadata,
        )
        return None

    def _run_target_forward(
        self,
        input_batch: InputBatch,
        batch_desc: BatchExecutionDescriptor,
        *,
        attn_metadata: AttentionMetadata | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n = batch_desc.num_tokens
        if batch_desc.use_cudagraph:
            assert batch_desc.graph_bucket is not None
            self._last_hidden = None
            self._last_local_logits = None
            self._local_logits_valid = True
            self.cudagraph.graphs[batch_desc.graph_bucket].replay()
            self.cudagraph.replays[batch_desc.graph_bucket] += 1
            aux_buf = self.model.model._aux_hidden_buf
            aux = aux_buf[:n] if (self.use_aux_hidden_states and aux_buf is not None) else None
            self._last_aux_hidden = aux
        else:
            reason = "prefill_or_mixed" if not batch_desc.decode_mode else "eager"
            self.cudagraph.eager[reason] += 1
            self._execute_graph_body(
                n,
                input_batch.max_seq_len_upper_bound >= _C4_INDEXER_SEQ_LEN_THRESHOLD,
                decode=batch_desc.decode_mode,
                force_prefill_a2a=batch_desc.unequal_dp_eager,
                use_prefill_tbo=batch_desc.use_prefill_tbo,
                attn_metadata=attn_metadata,
                return_aux_hidden=(batch_desc.dspark_active and self.use_aux_hidden_states),
            )
            aux = self._last_aux_hidden

        active = input_batch.num_tokens
        hidden = self.last_hidden(active) if active > 0 else self.hidden[:0]
        return hidden, aux

    def _execute_dummy_forward(self, batch_desc: BatchExecutionDescriptor) -> None:
        """Run dummy target forward + EP8 draft propose to stay in lockstep with peer DP."""
        dummy_batch = InputBatch.make_dummy(batch_desc.num_tokens, self.input_buffers)
        attn_metadata = self.prepare_attn(dummy_batch, batch_desc)
        self._run_target_forward(dummy_batch, batch_desc, attn_metadata=attn_metadata)
        if batch_desc.dspark_active and self.speculator is not None:
            self.speculator.propose_dummy(
                width=batch_desc.draft_width,
                k_next=batch_desc.draft_k_next,
                device=self.device,
            )

    @torch.inference_mode()
    def execute_dummy_batch(self) -> None:
        """Participate in DP sync + target forward + EP8 draft propose when peer DP is active."""
        batch_desc = dispatch_cg_and_sync_dp(
            self.cudagraph,
            num_tokens=0,
            is_decode=True,
            allow_graph=self.comp_cfg.use_cudagraph,
            dspark_active=False,
            dspark_draft_reqs=0,
            dspark_k_next=0,
            max_tokens=self.max_tokens,
            supports_unequal_dp_eager=self.supports_unequal_dp_eager,
            has_tbo_stream=(self.tbo_stream is not None),
        )
        if batch_desc.num_tokens > 0:
            self._execute_dummy_forward(batch_desc)

    # ------------------------------------------------------------------
    # MRV2 sample(), postprocess_sampled() & sample_tokens() (1:1 upstream)
    # ------------------------------------------------------------------

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        batch_desc: BatchExecutionDescriptor,
    ) -> SamplerOutput:
        """Dispatch to `Sampler` or `RejectionSampler` (mirrors upstream `GPUModelRunner.sample`)."""
        local_l = self.last_local_logits(input_batch.num_tokens)
        if batch_desc.dspark_active or input_batch.num_draft_tokens > 0:
            assert self.sampler.sampling_states is not None
            return self.rejection_sampler.sample_batch(
                hidden_states,
                input_batch,
                self.model.lm_head,
                self.sampler.sampling_states,
                self.req_states.prefill_len.gpu,
                self.input_buffers,
                local_logits=local_l,
                precomputed_greedy=self.sampled,
                decode_mode=batch_desc.decode_mode,
            )
        return self.sampler.sample_batch(
            hidden_states,
            input_batch,
            self.model.lm_head,
            self.req_states.prefill_len.gpu,
            self.input_buffers,
            local_logits=local_l,
            precomputed_greedy=self.sampled,
            decode_mode=batch_desc.decode_mode,
        )

    def postprocess_sampled(
        self,
        input_batch: InputBatch,
        sampler_output: SamplerOutput,
    ) -> None:
        """Update GPU `RequestState` in ONE fused Triton kernel (1:1 upstream)."""
        post_update(
            input_batch.idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens_gpu,
            sampler_output.sampled_token_ids,
            sampler_output.num_sampled,
            sampler_output.num_rejected,
            input_batch.query_start_loc,
        )

    @torch.inference_mode()
    def sample_tokens(self, grammar_output: Any = None) -> AsyncOutput | ModelRunnerOutput:
        del grammar_output
        state = self._execute_model_state
        self._execute_model_state = None
        if state is None:
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])

        input_batch = state.input_batch
        batch_desc = state.batch_desc

        # 1) Sample / reject-verify tokens on GPU.
        sampler_output = self.sample(state.hidden_states, input_batch, batch_desc)

        # 2) Launch AsyncOutput D2H immediately on `output_copy_stream` so D2H overlaps
        #    with GPU postprocess + DSpark observe/propose (exact upstream ordering!).
        async_out = self._launch_async_output(
            input_batch.req_ids,
            sampler_output.sampled_token_ids,
            sampler_output.num_sampled,
        )

        # 3) Postprocess GPU RequestState in ONE fused Triton kernel.
        self.postprocess_sampled(input_batch, sampler_output)

        # 4) Speculative DSpark observe + propose (updates `req_states.draft_tokens_gpu`).
        draft_req_ids: list[str] = []
        next_draft_gpu: torch.Tensor | None = None
        if batch_desc.dspark_active and self.speculator is not None:
            assert state.aux_hidden_states is not None
            draft_req_ids, next_draft_gpu = self.speculator.propose(
                input_batch,
                state.aux_hidden_states,
                sampler_output.num_sampled,
                self.req_states,
                width=batch_desc.draft_width,
                k_next=batch_desc.draft_k_next,
            )

        if self.async_scheduling:
            return async_out
        out = async_out.get_output()
        if next_draft_gpu is not None and next_draft_gpu.size(1) > 0 and draft_req_ids:
            d_lists = next_draft_gpu.tolist()
            out.draft_token_ids = {
                rid: [int(t) for t in dl] for rid, dl in zip(draft_req_ids, d_lists)
            }
        return out

    def _launch_async_output(
        self,
        req_ids: list[str],
        emitted_gpu: torch.Tensor,
        num_gpu: torch.Tensor,
    ) -> AsyncOutput:
        out_slot = self._out_slot
        self._out_slot = (out_slot + 1) & 3
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
            sampled_token_ids=[],
        )
        return AsyncOutput(
            mro,
            emitted_gpu,
            num_gpu,
            self.main_stream,
            self.output_copy_stream,
            host_sampled_buf=self._host_sampled[out_slot],
            host_num_buf=self._host_num_sampled[out_slot],
        )

    def close(self) -> None:
        self.cudagraph.close()
        if self.speculator is not None:
            self.speculator.release_graphs()
