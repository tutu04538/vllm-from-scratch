"""MRV2 GPUModelRunner mirroring `vllm/v1/worker/gpu/model_runner.py` 1:1.

Lifecycle (exact vLLM V1 MRV2 split):
1. `execute_model(scheduler_output)`:
   - `finish_requests` -> `add_requests` -> `update_requests` -> `block_tables.apply_staged()`
   - `dispatch_cg_and_sync_dp()` (single 2-rank CPU Gloo sync across DP pairs)
   - `prepare_inputs()` (GPU-resident fast path for pure decode/DSpark, mixed overlay for prefill+decode)
   - Target forward (CUDA Graph replay OR Eager with Prefill TBO + asymmetric FP8-A2A)
   - Stores `ExecuteModelState` and returns `None` (so `sample_tokens` runs next).
2. `sample_tokens(grammar_output=None)`:
   - Greedy (from graph) / Fused TP Online-LSE Gumbel-Max / FlashInfer Sampler
   - DSpark zero-sync GPU verification (Greedy & Branchless One-Hot Rejection)
   - Launches `AsyncOutput` immediately on dedicated `output_copy_stream`
   - Updates GPU-resident `RequestState` (`num_computed_tokens_gpu`, `last_sampled_tokens_gpu`)
   - Runs DSpark `observe_gpu` / `observe` + single-graph `propose` (DP-synced `draft_width`)
   - Returns `AsyncOutput` (async mode, resolved by `WorkerProc`'s background thread) or `ModelRunnerOutput`.
3. `execute_dummy_batch()`:
   - Participates in `dispatch_cg_and_sync_dp()` + target forward + EP8 `draft.propose()` when peer DP has work.
"""

from __future__ import annotations

from typing import Any

import torch

from ....config.vllm import VllmConfig
from ....distributed.parallel_state import get_tp_group
from ....kernels.fused_rejection_sample import (
    tp_gumbel_onehot_rejection_from_local_logits,
    tp_gumbel_sample_from_local_logits,
)
from ....model_executor.models.deepseek_v4 import (
    AttentionMetadata,
    C4AuxStreams,
    DeepseekV4ForCausalLM,
)
from ....sampling_params import SamplingParams
from ...core.sched.output import ModelRunnerOutput, SchedulerOutput
from ...sample import Sampler
from ...sample.sampler import prepare_probs
from ...spec_decode.dspark_proposer import DSparkProposer, _onehot_rejection_gpu_uniform
from .async_utils import AsyncOutput
from .block_table import BlockTables
from .cudagraph_utils import CUDAGraphManager
from .dp_utils import BatchExecutionDescriptor, dispatch_cg_and_sync_dp
from .input_batch import ExecuteModelState, InputBatch, InputBuffers, ReqSpan
from .states import RequestState

_GREEDY_PARAMS = SamplingParams(temperature=0.0)


class GPUModelRunner:
    """MRV2 GPU execution runner for DeepSeek-V4 (1:1 aligned with vLLM 0.28.0)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: DeepseekV4ForCausalLM,
        device: torch.device,
        *,
        proposer: DSparkProposer | None = None,
    ) -> None:
        assert model.kv_pool is not None, "Call model.allocate_kv_caches() before GPUModelRunner"
        self.vllm_config = vllm_config
        self.model = model
        self.device = device
        self.comp_cfg = vllm_config.compilation_config
        self.spec_cfg = vllm_config.speculative_config
        self.proposer = proposer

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
            if self.spec_cfg.method == "dspark"
            else 0
        )
        dspark_mb = (
            self.spec_cfg.max_batch_per_replica if self.spec_cfg.method == "dspark" else 0
        )
        self.max_spec_tokens = dspark_k
        self.draft_hook = (
            proposer.draft.make_target_hook() if proposer is not None else None
        )
        self._draft_hook_fn = self.draft_hook

        self.block_tables = BlockTables(
            model.kv_pool.config, self.max_requests, model.max_len, device
        )
        self.input_buffers = InputBuffers(self.max_tokens, self.max_requests, device)
        self.buffers = self.input_buffers  # alias for any helper/tests
        self.req_states = RequestState(
            self.max_requests,
            max_spec_tokens=max(1, dspark_k),
            device=device,
            is_tp_leader=get_tp_group().is_first_rank,
        )
        self.sampler = Sampler()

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
        self.local_logits = torch.empty(
            (self.cudagraph.max_captured_size, model.lm_head.shard_size),
            device=device,
            dtype=torch.bfloat16,
        )
        self._last_local_logits: torch.Tensor | None = None
        self.sampled = torch.empty(self.max_tokens, device=device, dtype=torch.long)

        # Alternating pinned host staging slots for zero-malloc AsyncOutput D2H.
        max_emit = max(1, dspark_k + 1)
        self._out_slot = 0
        self._host_sampled = [
            torch.empty((self.max_requests, max_emit), dtype=torch.long, pin_memory=True),
            torch.empty((self.max_requests, max_emit), dtype=torch.long, pin_memory=True),
        ]
        self._host_num_sampled = [
            torch.empty(self.max_requests, dtype=torch.long, pin_memory=True),
            torch.empty(self.max_requests, dtype=torch.long, pin_memory=True),
        ]
        self._stoch_idx_pin = torch.empty(self.max_tokens, dtype=torch.long, pin_memory=True)
        self._sample_rows_pin = torch.empty(self.max_tokens, dtype=torch.long, pin_memory=True)
        self._rng_step = 1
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
            fuse_c4_page_indices=c.fuse_c4_page_indices,
            group_ep_all_gather=(
                decode and c.group_ep_all_gather and n <= c.ep_gather_max_rows
            ),
            force_prefill_a2a=force_prefill_a2a,
        )

    def _use_tbo(self, n: int, *, decode: bool) -> bool:
        pc = self.vllm_config.parallel_config
        return (
            pc.enable_tbo
            and self.tbo_stream is not None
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
        use_prefill_tbo: bool = False,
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
                self.input_buffers.input_ids[:half],
                meta_a,
                self.input_buffers.input_ids[half:n],
                meta_b,
                self.tbo_stream,
            )
        elif (
            use_prefill_tbo
            and self.tbo_stream is not None
            and not decode
            and n >= 16
            and n % (2 * max(1, get_tp_group().world_size)) == 0
        ):
            half = n // 2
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
            hidden = self.model.forward_tbo(
                self.input_buffers.input_ids[:half],
                meta_a,
                self.input_buffers.input_ids[half:n],
                meta_b,
                self.tbo_stream,
                draft_hook=self.draft_hook,
            )
        else:
            meta = self._build_attention_metadata(
                0, n, long_index, decode=decode, force_prefill_a2a=force_prefill_a2a
            )
            hidden = self.model.forward(
                self.input_buffers.input_ids[:n], meta, draft_hook=self.draft_hook
            )

        if decode and n <= self.hidden.size(0):
            self.hidden[:n].copy_(hidden)
            self._last_hidden = None
        else:
            self._last_hidden = hidden

        if sample_rows is None:
            if decode and n <= self.local_logits.size(0):
                torch.mm(hidden, self.model.lm_head.weight.T, out=self.local_logits[:n])
                self._last_local_logits = None
                self.sampled[:n].copy_(
                    self.model.lm_head.greedy_from_shard(self.local_logits[:n])
                )
            else:
                local_l = torch.mm(hidden, self.model.lm_head.weight.T)
                self._last_local_logits = local_l
                self.sampled[:n].copy_(self.model.lm_head.greedy_from_shard(local_l))
        elif sample_rows:
            self._last_local_logits = None
            k_sr = len(sample_rows)
            self._sample_rows_pin[:k_sr].copy_(torch.tensor(sample_rows, dtype=torch.long))
            index = self._sample_rows_pin[:k_sr].to(self.device, non_blocking=True)
            self.sampled.index_copy_(
                0, index, self.model.greedy(hidden.index_select(0, index))
            )

    def last_hidden(self, n: int) -> torch.Tensor:
        if self._last_hidden is not None:
            return self._last_hidden[:n]
        return self.hidden[:n]

    def last_local_logits(self, n: int) -> torch.Tensor | None:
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
        for r in (1, 16):
            if r <= self.local_logits.size(0):
                for top_p_w in (1.0, 0.95):
                    _ = tp_gumbel_sample_from_local_logits(
                        self.local_logits[:r],
                        temperature=0.6,
                        shard_start=shard_start,
                        vocab_size=vocab_size,
                        seed=3,
                        tp_group=tp,
                        top_p=top_p_w,
                    )
        if self.proposer is not None and self.max_spec_tokens > 0:
            k_list = sorted({3, self.max_spec_tokens})
            for k in k_list:
                for b in (1, 2, 16):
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
        self.input_buffers.prepare_dummy(self.max_tokens)
        self.cudagraph.capture_all(self._execute_graph_body, sizes=sizes)
        self.warmup_deepgemm_eager_buckets()
        self._warmup_fused_rejection_kernels()
        if self.proposer is not None:
            self.proposer.draft.capture_graphs(
                pool=self.cudagraph.pool,
                shared_expert_stream=self.shared_expert_stream,
            )

    # ------------------------------------------------------------------
    # MRV2 RequestState & BlockTables delta updates (vLLM 0.28.0 mirror)
    # ------------------------------------------------------------------

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        for req_id in scheduler_output.finished_req_ids:
            slot = self.req_states.remove_request(req_id)
            if slot is not None:
                self.block_tables.release_owner(slot)
            if self.proposer is not None:
                self.proposer.clear_request(req_id)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req in scheduler_output.scheduled_new_reqs:
            slot = self.req_states.add_request(
                new_req.req_id,
                new_req.prompt_token_ids,
                new_req.sampling_params,
                num_computed_tokens=new_req.num_computed_tokens,
            )
            self.block_tables.stage_groups(slot, new_req.block_ids, overwrite_all=True)

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        cached = scheduler_output.scheduled_cached_reqs
        for req_id in cached.resumed_from_preemption:
            if req_id in self.req_states.req_id_to_slot:
                slot = self.req_states.get_slot(req_id)
                self.req_states.has_gpu_decode_state[req_id] = False
                self.req_states.num_computed_tokens_gpu[slot].zero_()
        for req_id, block_ids in cached.new_block_ids.items():
            slot = self.req_states.get_slot(req_id)
            self.block_tables.stage_groups(
                slot,
                block_ids,
                overwrite_all=(req_id in cached.resumed_from_preemption),
            )

    # ------------------------------------------------------------------
    # MRV2 prepare_inputs()
    # ------------------------------------------------------------------

    def _analyze_batch(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[list[ReqSpan], bool, int, int]:
        """Classify every scheduled request (prefill vs decode/spec, final chunk vs mid-chunk)."""
        spans: list[ReqSpan] = []
        offset = 0
        all_decode = True
        num_final_reqs = 0
        max_pos_hint = 0

        new_starts = {nr.req_id: nr.num_computed_tokens for nr in scheduler_output.scheduled_new_reqs}
        cached_starts = scheduler_output.scheduled_cached_reqs.num_computed_tokens
        spec_map = scheduler_output.scheduled_spec_decode_tokens

        for req_id, count in scheduler_output.num_scheduled_tokens.items():
            if count <= 0:
                continue
            slot = self.req_states.get_slot(req_id)
            start = new_starts.get(req_id, cached_starts.get(req_id, 0))
            prompt_len = self.req_states.prompt_len[req_id]
            k_spec = len(spec_map.get(req_id, ()))
            has_gpu = self.req_states.has_gpu_decode_state.get(req_id, False)

            # Decode iff prompt was already fully computed (`start >= prompt_len` or GPU decode state active).
            is_decode_req = has_gpu or (start >= prompt_len)
            if not is_decode_req:
                all_decode = False
                is_final_chunk = (start + count) >= prompt_len
            else:
                is_final_chunk = True

            if is_final_chunk:
                num_final_reqs += 1
            max_pos_hint = max(max_pos_hint, start + count - 1)

            spans.append(
                ReqSpan(
                    req_id=req_id,
                    slot=slot,
                    offset=offset,
                    count=count,
                    start_pos=start,
                    k_spec=k_spec,
                    is_decode=is_decode_req,
                    is_final_chunk=is_final_chunk,
                    has_gpu_state=has_gpu,
                )
            )
            offset += count

        return spans, all_decode, num_final_reqs, max_pos_hint

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        spans: list[ReqSpan],
        batch_desc: BatchExecutionDescriptor,
        max_pos_hint: int,
    ) -> InputBatch:
        padded = batch_desc.num_tokens
        if not spans:
            self.input_buffers.prepare_dummy(padded)
            return InputBatch(
                spans=[],
                active_tokens=0,
                padded_tokens=padded,
                pure_gpu_decode=True,
                uniform_k_spec=0,
                sample_rows=None,
                max_pos_hint=max_pos_hint,
            )

        # Fast path: pure decode/DSpark where all reqs live in GPU RequestState and share K!
        k_set = {sp.k_spec for sp in spans}
        pure_gpu_decode = (
            batch_desc.decode_mode
            and len(k_set) == 1
            and all(sp.is_decode and sp.has_gpu_state for sp in spans)
        )
        if pure_gpu_decode:
            k_spec = next(iter(k_set))
            slots_gpu = self.input_buffers.copy_slots_async([sp.slot for sp in spans])
            active = self.input_buffers.prepare_gpu_decode_step(
                slots_gpu,
                self.req_states.num_computed_tokens_gpu,
                self.req_states.last_sampled_tokens_gpu,
                self.req_states.draft_tokens_gpu,
                k_spec,
                padded,
            )
            return InputBatch(
                spans=spans,
                active_tokens=active,
                padded_tokens=padded,
                pure_gpu_decode=True,
                uniform_k_spec=k_spec,
                sample_rows=None,
                max_pos_hint=max(max_pos_hint, 2052),
            )

        # General path: prefill, mixed prefill+decode, or heterogeneous K.
        ids: list[int] = []
        positions: list[int] = []
        owners: list[int] = []
        gpu_decode_entries: list[tuple[int, int, int]] = []
        sample_rows: list[int] = []
        prefill_indices: list[int] = []
        prefill_owners: list[int] = []
        prefill_positions: list[int] = []

        spec_map = scheduler_output.scheduled_spec_decode_tokens
        for sp in spans:
            if sp.is_decode and sp.has_gpu_state:
                # Placeholders in CPU list; overwritten directly on GPU with zero CPU sync!
                gpu_decode_entries.append((sp.offset, sp.slot, sp.k_spec))
                ids.extend([0] * sp.count)
                positions.extend(range(sp.start_pos, sp.start_pos + sp.count))
                owners.extend([sp.slot] * sp.count)
                sample_rows.extend(range(sp.offset, sp.offset + sp.count))
            else:
                # Prefill chunk (or sync-mode decode with concrete CPU tokens).
                prompt = self.req_states.prompt_token_ids[sp.req_id]
                base = sp.count - sp.k_spec
                chunk_ids = prompt[sp.start_pos : sp.start_pos + base]
                if len(chunk_ids) < base:
                    chunk_ids = list(chunk_ids) + [0] * (base - len(chunk_ids))
                if sp.k_spec > 0:
                    chunk_ids = list(chunk_ids) + list(spec_map.get(sp.req_id, [0] * sp.k_spec))
                chunk_pos = list(range(sp.start_pos, sp.start_pos + sp.count))
                ids.extend(chunk_ids)
                positions.extend(chunk_pos)
                owners.extend([sp.slot] * sp.count)
                if not sp.is_decode:
                    prefill_indices.extend(range(sp.offset, sp.offset + sp.count))
                    prefill_owners.extend([sp.slot] * sp.count)
                    prefill_positions.extend(chunk_pos)
                if sp.is_final_chunk:
                    if sp.k_spec > 0:
                        sample_rows.extend(range(sp.offset, sp.offset + sp.count))
                    else:
                        sample_rows.append(sp.offset + sp.count - 1)

        active = self.input_buffers.prepare_mixed_step(
            ids,
            positions,
            owners,
            padded,
            gpu_decode_entries=gpu_decode_entries,
            num_computed_gpu=self.req_states.num_computed_tokens_gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            draft_tokens_gpu=self.req_states.draft_tokens_gpu,
        )
        return InputBatch(
            spans=spans,
            active_tokens=active,
            padded_tokens=padded,
            pure_gpu_decode=False,
            uniform_k_spec=(next(iter(k_set)) if len(k_set) == 1 else None),
            sample_rows=(None if batch_desc.decode_mode else sample_rows),
            prefill_indices=prefill_indices,
            prefill_owners=prefill_owners,
            prefill_positions=prefill_positions,
            max_pos_hint=max(max_pos_hint, 2052 if gpu_decode_entries else 0),
        )

    # ------------------------------------------------------------------
    # MRV2 execute_model() -> returns None when sample_tokens() should follow
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        *,
        allow_graph: bool = True,
    ) -> ModelRunnerOutput | None:
        self.finish_requests(scheduler_output)
        self.add_requests(scheduler_output)
        self.update_requests(scheduler_output)
        self.block_tables.apply_staged()

        spans, is_decode, num_final_reqs, max_pos_hint = self._analyze_batch(
            scheduler_output
        )
        num_tokens = scheduler_output.total_num_scheduled_tokens
        dspark_active = bool(scheduler_output.dspark_active and self.proposer is not None)
        dspark_draft_reqs = num_final_reqs if dspark_active else 0
        dspark_k_next = (
            scheduler_output.num_spec_tokens_to_schedule if dspark_active else 0
        )

        batch_desc = dispatch_cg_and_sync_dp(
            self.cudagraph,
            num_tokens=num_tokens,
            is_decode=(is_decode if num_tokens > 0 else True),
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

        self.draft_hook = (
            self._draft_hook_fn
            if (batch_desc.dspark_active and self._draft_hook_fn is not None)
            else None
        )
        input_batch = self.prepare_inputs(scheduler_output, spans, batch_desc, max_pos_hint)
        self._run_target_forward(input_batch, batch_desc)
        if num_tokens == 0:
            # Local DP rank had 0 scheduled tokens (e.g. finish_requests cleanup step)
            # while peer DP rank ran a real batch: participate in EP8 draft propose if
            # needed and return empty ModelRunnerOutput directly (sample_tokens won't be called).
            if (
                batch_desc.dspark_active
                and batch_desc.draft_width > 0
                and batch_desc.draft_k_next > 0
                and self.proposer is not None
            ):
                zeros = torch.zeros(batch_desc.draft_width, dtype=torch.long, device=self.device)
                _ = self.proposer.draft.propose(
                    zeros, zeros, zeros, num_candidates=batch_desc.draft_k_next
                )
            self._execute_model_state = None
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])

        self._execute_model_state = ExecuteModelState(
            scheduler_output=scheduler_output,
            batch_desc=batch_desc,
            input_batch=input_batch,
        )
        return None

    def _run_target_forward(
        self,
        input_batch: InputBatch,
        batch_desc: BatchExecutionDescriptor,
    ) -> None:
        if batch_desc.use_cudagraph:
            assert batch_desc.graph_bucket is not None
            self._last_hidden = None
            self._last_local_logits = None
            self.cudagraph.graphs[batch_desc.graph_bucket].replay()
            self.cudagraph.replays[batch_desc.graph_bucket] += 1
        else:
            reason = "prefill_or_mixed" if not batch_desc.decode_mode else "eager"
            self.cudagraph.eager[reason] += 1
            self._execute_graph_body(
                batch_desc.num_tokens,
                input_batch.max_pos_hint >= 2051,
                input_batch.sample_rows,
                decode=batch_desc.decode_mode,
                force_prefill_a2a=batch_desc.unequal_dp_eager,
                use_prefill_tbo=batch_desc.use_prefill_tbo,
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
        if batch_desc.num_tokens == 0:
            return

        self.draft_hook = (
            self._draft_hook_fn
            if (batch_desc.dspark_active and self._draft_hook_fn is not None)
            else None
        )
        self.input_buffers.prepare_dummy(batch_desc.num_tokens)
        dummy_batch = InputBatch(
            spans=[],
            active_tokens=0,
            padded_tokens=batch_desc.num_tokens,
            pure_gpu_decode=True,
            uniform_k_spec=0,
            sample_rows=None,
            max_pos_hint=0,
        )
        self._run_target_forward(dummy_batch, batch_desc)

        if (
            batch_desc.dspark_active
            and batch_desc.draft_width > 0
            and batch_desc.draft_k_next > 0
            and self.proposer is not None
        ):
            zeros = torch.zeros(batch_desc.draft_width, dtype=torch.long, device=self.device)
            _ = self.proposer.draft.propose(
                zeros, zeros, zeros, num_candidates=batch_desc.draft_k_next
            )

    # ------------------------------------------------------------------
    # MRV2 sample_tokens() -> returns AsyncOutput (async) or ModelRunnerOutput (sync)
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def sample_tokens(self, grammar_output: Any = None) -> AsyncOutput | ModelRunnerOutput:
        state = self._execute_model_state
        self._execute_model_state = None
        if state is None:
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])

        batch_desc = state.batch_desc
        input_batch = state.input_batch
        spans = input_batch.spans

        # 1) Advance non-final prefill chunks' GPU computed position.
        non_final_spans = [sp for sp in spans if not sp.is_final_chunk]
        final_spans = [sp for sp in spans if sp.is_final_chunk]
        for sp in non_final_spans:
            self.req_states.num_computed_tokens_gpu[sp.slot].fill_(sp.start_pos + sp.count)
            self.req_states.has_gpu_decode_state[sp.req_id] = False

        if batch_desc.dspark_active and self.proposer is not None:
            return self._sample_and_propose_dspark(input_batch, batch_desc, final_spans)
        return self._sample_standard(input_batch, batch_desc, final_spans)

    def _sample_standard(
        self,
        input_batch: InputBatch,
        batch_desc: BatchExecutionDescriptor,
        final_spans: list[ReqSpan],
    ) -> AsyncOutput | ModelRunnerOutput:
        b = len(final_spans)
        if b == 0:
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])

        req_ids = [sp.req_id for sp in final_spans]
        sample_row_indices = [sp.offset + sp.count - 1 for sp in final_spans]
        contiguous_decode = (
            batch_desc.decode_mode
            and b == input_batch.active_tokens
            and sample_row_indices[0] == 0
            and sample_row_indices[-1] == b - 1
        )
        if contiguous_decode:
            sampled_1d = self.sampled[:b].clone()
        else:
            self.input_buffers._row_idx_pin[:b].copy_(
                torch.tensor(sample_row_indices, dtype=torch.long)
            )
            idx_gpu = self.input_buffers._row_idx_pin[:b].to(self.device, non_blocking=True)
            sampled_1d = self.sampled.index_select(0, idx_gpu)

        # Apply stochastic sampling where temperature > 0.
        stoch_positions = [
            i for i, sp in enumerate(final_spans)
            if not self.req_states.sampling_params[sp.req_id].is_greedy
        ]
        if stoch_positions:
            tp = get_tp_group()
            h_src = self.last_hidden(input_batch.active_tokens)
            params_list = [self.req_states.sampling_params[final_spans[i].req_id] for i in stoch_positions]
            gens = [self.req_states.generators[final_spans[i].req_id] for i in stoch_positions]

            if len(stoch_positions) == b and contiguous_decode:
                p0 = params_list[0]
                pure_uniform = (
                    all(g is None for g in gens)
                    and p0.temperature > 0.0
                    and p0.top_k <= 0
                    and all(
                        (p.temperature, p.top_k, p.top_p, p.min_p)
                        == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                        for p in params_list
                    )
                )
                local_l = self.last_local_logits(b)
                if pure_uniform and local_l is not None:
                    lm = self.model.lm_head
                    self._rng_step += 1
                    sampled_1d = tp_gumbel_sample_from_local_logits(
                        local_l,
                        temperature=p0.temperature,
                        shard_start=lm.tp_rank * lm.shard_size,
                        vocab_size=lm.num_embeddings,
                        seed=self._rng_step,
                        tp_group=tp,
                        top_p=p0.top_p,
                        min_p=p0.min_p,
                    )
                else:
                    logits = (
                        self.model.lm_head.gather_from_shard(local_l)
                        if local_l is not None
                        else self.model.compute_logits(h_src[:b])
                    )
                    sampled_1d = self.sampler(logits, params_list, gens, tp_group=tp)
            else:
                rows_for_stoch = [sample_row_indices[i] for i in stoch_positions]
                k_st = len(rows_for_stoch)
                self._stoch_idx_pin[:k_st].copy_(torch.tensor(rows_for_stoch, dtype=torch.long))
                row_gpu = self._stoch_idx_pin[:k_st].to(self.device, non_blocking=True)
                logits = self.model.compute_logits(h_src.index_select(0, row_gpu))
                tok_st = self.sampler(logits, params_list, gens, tp_group=tp)
                pos_gpu = torch.tensor(stoch_positions, dtype=torch.long, device=self.device)
                sampled_1d.index_copy_(0, pos_gpu, tok_st)

        # Launch async D2H immediately on output_copy_stream (BEFORE GPU state updates!).
        out_slot = self._out_slot
        self._out_slot = 1 - out_slot
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
            sampled_token_ids=[],
        )
        num_1d = torch.ones(b, dtype=torch.long, device=self.device)
        async_out = AsyncOutput(
            mro,
            sampled_1d.unsqueeze(1),
            num_1d,
            self.main_stream,
            self.output_copy_stream,
            host_sampled_buf=self._host_sampled[out_slot],
            host_num_buf=self._host_num_sampled[out_slot],
        )

        # Postprocess GPU RequestState for next async step (zero CPU sync).
        slots_gpu = self.input_buffers.copy_slots_async([sp.slot for sp in final_spans])
        self.req_states.last_sampled_tokens_gpu.index_copy_(
            0, slots_gpu, sampled_1d.to(torch.int32)
        )
        if all(sp.is_decode and sp.has_gpu_state for sp in final_spans):
            self.req_states.num_computed_tokens_gpu.index_add_(
                0, slots_gpu, torch.ones(b, dtype=torch.int64, device=self.device)
            )
        else:
            for sp in final_spans:
                if sp.is_decode and sp.has_gpu_state:
                    self.req_states.num_computed_tokens_gpu[sp.slot] += 1
                else:
                    self.req_states.num_computed_tokens_gpu[sp.slot].fill_(sp.start_pos + sp.count)
                self.req_states.has_gpu_decode_state[sp.req_id] = True

        return async_out if self.async_scheduling else async_out.get_output()

    def _sample_and_propose_dspark(
        self,
        input_batch: InputBatch,
        batch_desc: BatchExecutionDescriptor,
        final_spans: list[ReqSpan],
    ) -> AsyncOutput | ModelRunnerOutput:
        assert self.proposer is not None
        draft = self.proposer.draft
        device = self.device
        b = len(final_spans)
        k_next = batch_desc.draft_k_next
        width = batch_desc.draft_width

        # Observe any prefill rows first (chunked prefill & final prefill).
        if input_batch.prefill_indices:
            draft.observe(
                input_batch.prefill_indices,
                input_batch.prefill_owners,
                input_batch.prefill_positions,
            )

        if b == 0:
            if width > 0 and k_next > 0:
                zeros = torch.zeros(width, dtype=torch.long, device=device)
                _ = draft.propose(zeros, zeros, zeros, num_candidates=k_next)
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])

        req_ids = [sp.req_id for sp in final_spans]
        slots_list = [sp.slot for sp in final_spans]
        slots_gpu = self.input_buffers.copy_slots_async(slots_list)

        # ---- Fast Path: Pure-Decode Uniform-K GPU Verify + Observe + Propose (ZERO CPU sync!) ----
        k_set = {sp.k_spec for sp in final_spans}
        local_all_decode = all(sp.is_decode for sp in input_batch.spans)
        fast_uniform = (
            local_all_decode
            and len(k_set) == 1
            and b == len(input_batch.spans)
            and input_batch.active_tokens <= draft.window
        )
        uniform_params: SamplingParams | None = None
        all_greedy = all(self.req_states.sampling_params[rid].is_greedy for rid in req_ids)
        if fast_uniform and not all_greedy:
            all_unseeded = all(
                (not self.req_states.sampling_params[rid].is_greedy)
                and self.req_states.generators[rid] is None
                for rid in req_ids
            )
            if all_unseeded:
                p0 = self.req_states.sampling_params[req_ids[0]]
                if all(
                    (
                        self.req_states.sampling_params[rid].temperature,
                        self.req_states.sampling_params[rid].top_k,
                        self.req_states.sampling_params[rid].top_p,
                        self.req_states.sampling_params[rid].min_p,
                    )
                    == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                    for rid in req_ids
                ):
                    uniform_params = p0
                else:
                    fast_uniform = False
            else:
                fast_uniform = False

        if fast_uniform:
            k_cur = next(iter(k_set))
            stride = k_cur + 1
            active = b * stride
            draft_mat = self.input_buffers.input_ids[:active].view(b, stride)[:, 1:].to(torch.long)

            if all_greedy:
                target_mat = self.sampled[:active].view(b, stride)
                if k_cur > 0:
                    matches = target_mat[:, :k_cur] == draft_mat
                    n_acc = matches.to(torch.long).cumprod(dim=1).sum(dim=1)
                else:
                    n_acc = torch.zeros(b, dtype=torch.long, device=device)
                n_emit_gpu = n_acc + 1
                emitted_gpu = target_mat
            else:
                assert uniform_params is not None
                tp = get_tp_group()
                local_l = self.last_local_logits(active)
                if local_l is not None and uniform_params.top_k <= 0:
                    lm = self.model.lm_head
                    self._rng_step += 1
                    n_emit_gpu, emitted_gpu = tp_gumbel_onehot_rejection_from_local_logits(
                        local_l,
                        draft_mat,
                        temperature=uniform_params.temperature,
                        shard_start=lm.tp_rank * lm.shard_size,
                        vocab_size=lm.num_embeddings,
                        seed=self._rng_step,
                        tp_group=tp,
                        top_p=uniform_params.top_p,
                        min_p=uniform_params.min_p,
                    )
                else:
                    logits = (
                        self.model.lm_head.gather_from_shard(local_l)
                        if local_l is not None
                        else self.model.compute_logits(self.last_hidden(active))
                    )
                    buf = torch.empty((b, stride + 1), dtype=torch.long, device=device)
                    if tp.is_first_rank:
                        probs_3d = prepare_probs(logits, uniform_params).view(b, stride, -1)
                        k_lens_t = torch.full((b,), k_cur, dtype=torch.long, device=device)
                        n_e, em = _onehot_rejection_gpu_uniform(probs_3d, draft_mat, k_lens_t)
                        buf[:, 0] = n_e
                        buf[:, 1:] = em
                    if tp.world_size > 1:
                        tp.broadcast(buf, src=0)
                    n_emit_gpu = buf[:, 0]
                    emitted_gpu = buf[:, 1:]

            # 1) Launch AsyncOutput D2H IMMEDIATELY so D2H overlaps with observe + propose!
            out_slot = self._out_slot
            self._out_slot = 1 - out_slot
            mro = ModelRunnerOutput(
                req_ids=req_ids,
                req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
                sampled_token_ids=[],
            )
            async_out = AsyncOutput(
                mro,
                emitted_gpu,
                n_emit_gpu,
                self.main_stream,
                self.output_copy_stream,
                host_sampled_buf=self._host_sampled[out_slot],
                host_num_buf=self._host_num_sampled[out_slot],
            )

            # 2) Postprocess GPU RequestState.
            row_idx = torch.arange(b, device=device, dtype=torch.long)
            bonus_tok_gpu = emitted_gpu[row_idx, n_emit_gpu - 1]
            base_pos = self.input_buffers.positions[:active].view(b, stride)[:, 0]
            new_pos_gpu = base_pos + n_emit_gpu
            self.req_states.num_computed_tokens_gpu.index_copy_(0, slots_gpu, new_pos_gpu)
            self.req_states.last_sampled_tokens_gpu.index_copy_(
                0, slots_gpu, bonus_tok_gpu.to(torch.int32)
            )
            for rid in req_ids:
                self.req_states.has_gpu_decode_state[rid] = True

            # 3) GPU Observe (only committed positions j < n_emit_gpu[i]).
            j_offs = torch.arange(stride, device=device, dtype=torch.long)
            commit_mask = j_offs.unsqueeze(0) < n_emit_gpu.unsqueeze(1)
            obs_idx = torch.arange(active, device=device, dtype=torch.long)
            obs_pos = (base_pos.unsqueeze(1) + j_offs.unsqueeze(0)).reshape(-1)
            win = draft.window
            real_slots = (
                slots_gpu.unsqueeze(1) * win + (obs_pos.view(b, stride) % win)
            ).reshape(-1)
            pad_slots = obs_idx % win
            obs_slot = torch.where(commit_mask.reshape(-1), real_slots, pad_slots)
            draft.observe_gpu(obs_idx, obs_pos, obs_slot)

            # 4) GPU Propose (single unified CUDA Graph padded to DP-synced width).
            next_draft_gpu = self._run_draft_propose(
                slots_gpu, bonus_tok_gpu, new_pos_gpu, width=width, k_next=k_next
            )
            if k_next > 0:
                self.req_states.draft_tokens_gpu[slots_gpu, :k_next] = next_draft_gpu.to(
                    torch.int32
                )

            if self.async_scheduling:
                return async_out
            out = async_out.get_output()
            if k_next > 0:
                d_lists = next_draft_gpu.tolist()
                out.draft_token_ids = {rid: [int(t) for t in dl] for rid, dl in zip(req_ids, d_lists)}
            return out

        # ---- General Path: Final Prefill, Mixed Prefill+Decode, Heterogeneous K, or Seeded ----
        # Batched: computes ALL stochastic logits in ONE lm_head GEMM + ONE tp.broadcast!
        max_stride = max((sp.k_spec + 1 for sp in final_spans), default=1)
        emitted_gpu = torch.zeros((b, max_stride), dtype=torch.long, device=device)
        n_emit_gpu = torch.ones(b, dtype=torch.long, device=device)
        new_pos_gpu = torch.zeros(b, dtype=torch.int64, device=device)
        tp = get_tp_group()
        h_src = self.last_hidden(input_batch.active_tokens)

        # 1) Batched stochastic logits & rejection across ALL stochastic requests in one shot.
        stoch_items: list[tuple[int, ReqSpan, SamplingParams, torch.Generator | None, int, int]] = []
        stoch_row_indices: list[int] = []
        for i, sp in enumerate(final_spans):
            params = self.req_states.sampling_params[sp.req_id]
            if not params.is_greedy:
                gen = self.req_states.generators[sp.req_id]
                if not sp.is_decode:
                    r0 = sp.offset + sp.count - 1
                    ln = 1
                else:
                    r0 = sp.offset
                    ln = sp.k_spec + 1
                stoch_items.append((i, sp, params, gen, len(stoch_row_indices), ln))
                stoch_row_indices.extend(range(r0, r0 + ln))

        if stoch_items:
            n_sr = len(stoch_row_indices)
            self._stoch_idx_pin[:n_sr].copy_(torch.tensor(stoch_row_indices, dtype=torch.long))
            sr_gpu = self._stoch_idx_pin[:n_sr].to(device, non_blocking=True)
            all_logits = self.model.compute_logits(h_src.index_select(0, sr_gpu))
            buf = torch.zeros((len(stoch_items), max_stride + 1), dtype=torch.long, device=device)
            if tp.is_first_rank:
                p0 = stoch_items[0][2]
                same_p = all(
                    (it[2].temperature, it[2].top_k, it[2].top_p, it[2].min_p)
                    == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                    for it in stoch_items
                )
                all_probs = prepare_probs(all_logits, p0) if same_p else None
                for idx_s, (_i, sp, params, gen, off_s, ln_s) in enumerate(stoch_items):
                    p_slice = (
                        all_probs[off_s : off_s + ln_s]
                        if all_probs is not None
                        else prepare_probs(all_logits[off_s : off_s + ln_s], params)
                    )
                    if not sp.is_decode or sp.k_spec == 0:
                        tok = torch.multinomial(p_slice[-1:], 1, generator=gen).squeeze()
                        buf[idx_s, 0] = 1
                        buf[idx_s, 1] = tok
                    else:
                        k_c = sp.k_spec
                        draft_i = self.input_buffers.input_ids[
                            sp.offset + 1 : sp.offset + 1 + k_c
                        ].to(torch.long)
                        if gen is None:
                            n_e_1, em_1 = _onehot_rejection_gpu_uniform(
                                p_slice.unsqueeze(0),
                                draft_i.unsqueeze(0),
                                torch.tensor([k_c], dtype=torch.long, device=device),
                            )
                            buf[idx_s, 0] = n_e_1[0]
                            buf[idx_s, 1 : 1 + ln_s] = em_1[0]
                        else:
                            u = torch.rand(k_c, device=device, dtype=torch.float32, generator=gen)
                            p_tok = p_slice[:k_c].gather(1, draft_i.unsqueeze(1)).squeeze(1)
                            acc_mask = (u < p_tok).tolist()
                            res: list[int] = []
                            rej = -1
                            for ci, ok in enumerate(acc_mask):
                                if ok:
                                    res.append(int(draft_i[ci].item()))
                                else:
                                    rej = ci
                                    break
                            if rej >= 0:
                                residual = p_slice[rej].clone()
                                residual[draft_i[rej]] = 0.0
                                r_sum = residual.sum()
                                dist_v = residual / r_sum if float(r_sum.item()) > 1e-12 else p_slice[rej]
                                res.append(int(torch.multinomial(dist_v.unsqueeze(0), 1, generator=gen).item()))
                            else:
                                res.append(int(torch.multinomial(p_slice[k_c : k_c + 1], 1, generator=gen).item()))
                            buf[idx_s, 0] = len(res)
                            buf[idx_s, 1 : 1 + len(res)] = torch.tensor(res, dtype=torch.long, device=device)
            if tp.world_size > 1:
                tp.broadcast(buf, src=0)
            for idx_s, (i, _sp, _p, _g, _o, _l) in enumerate(stoch_items):
                n_emit_gpu[i] = buf[idx_s, 0]
                emitted_gpu[i] = buf[idx_s, 1:]

        # 2) Fill greedy results + collect decode observe indices.
        dec_obs_indices: list[torch.Tensor] = []
        dec_obs_positions: list[torch.Tensor] = []
        dec_obs_slots: list[torch.Tensor] = []
        win = draft.window

        for i, sp in enumerate(final_spans):
            params = self.req_states.sampling_params[sp.req_id]
            k_c = sp.k_spec
            stride_i = k_c + 1

            if not sp.is_decode:
                if params.is_greedy:
                    emitted_gpu[i, 0] = self.sampled[sp.offset + sp.count - 1]
                    n_emit_gpu[i] = 1
                new_pos_gpu[i] = sp.start_pos + sp.count
            else:
                if params.is_greedy:
                    t_vec = self.sampled[sp.offset : sp.offset + stride_i]
                    if k_c > 0:
                        draft_i = self.input_buffers.input_ids[
                            sp.offset + 1 : sp.offset + stride_i
                        ].to(torch.long)
                        m = (t_vec[:k_c] == draft_i).to(torch.long).cumprod(dim=0).sum()
                    else:
                        m = torch.zeros((), dtype=torch.long, device=device)
                    emitted_gpu[i, :stride_i] = t_vec
                    n_emit_gpu[i] = m + 1

                base_p = self.input_buffers.positions[sp.offset]
                new_pos_gpu[i] = base_p + n_emit_gpu[i]
                j_offs = torch.arange(stride_i, device=device, dtype=torch.long)
                cmask = j_offs < n_emit_gpu[i]
                o_idx = torch.arange(sp.offset, sp.offset + stride_i, device=device, dtype=torch.long)
                o_pos = base_p + j_offs
                real_s = sp.slot * win + (o_pos % win)
                pad_s = (torch.arange(stride_i, device=device, dtype=torch.long) + i * stride_i) % win
                dec_obs_indices.append(o_idx)
                dec_obs_positions.append(o_pos)
                dec_obs_slots.append(torch.where(cmask, real_s, pad_s))

        # Launch AsyncOutput D2H immediately.
        out_slot = self._out_slot
        self._out_slot = 1 - out_slot
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
            sampled_token_ids=[],
        )
        async_out = AsyncOutput(
            mro,
            emitted_gpu,
            n_emit_gpu,
            self.main_stream,
            self.output_copy_stream,
            host_sampled_buf=self._host_sampled[out_slot],
            host_num_buf=self._host_num_sampled[out_slot],
        )

        # Observe decode rows in mixed batch (if any).
        if dec_obs_indices:
            draft.observe_gpu(
                torch.cat(dec_obs_indices),
                torch.cat(dec_obs_positions),
                torch.cat(dec_obs_slots),
            )

        row_idx = torch.arange(b, device=device, dtype=torch.long)
        bonus_tok_gpu = emitted_gpu[row_idx, n_emit_gpu - 1]
        self.req_states.num_computed_tokens_gpu.index_copy_(0, slots_gpu, new_pos_gpu)
        self.req_states.last_sampled_tokens_gpu.index_copy_(
            0, slots_gpu, bonus_tok_gpu.to(torch.int32)
        )
        for rid in req_ids:
            self.req_states.has_gpu_decode_state[rid] = True

        next_draft_gpu = self._run_draft_propose(
            slots_gpu, bonus_tok_gpu, new_pos_gpu, width=width, k_next=k_next
        )
        if k_next > 0:
            self.req_states.draft_tokens_gpu[slots_gpu, :k_next] = next_draft_gpu.to(torch.int32)

        if self.async_scheduling:
            return async_out
        out = async_out.get_output()
        if k_next > 0:
            d_lists = next_draft_gpu.tolist()
            out.draft_token_ids = {rid: [int(t) for t in dl] for rid, dl in zip(req_ids, d_lists)}
        return out

    def _run_draft_propose(
        self,
        slots_gpu: torch.Tensor,
        bonus_tok_gpu: torch.Tensor,
        new_pos_gpu: torch.Tensor,
        *,
        width: int,
        k_next: int,
    ) -> torch.Tensor:
        assert self.proposer is not None
        b = int(slots_gpu.size(0))
        if width <= 0 or k_next <= 0:
            return torch.empty((b, 0), dtype=torch.long, device=self.device)
        if width > b:
            own_p = torch.zeros(width, dtype=torch.long, device=self.device)
            bon_p = torch.zeros(width, dtype=torch.long, device=self.device)
            pos_p = torch.zeros(width, dtype=torch.long, device=self.device)
            own_p[:b].copy_(slots_gpu)
            bon_p[:b].copy_(bonus_tok_gpu)
            pos_p[:b].copy_(new_pos_gpu)
        else:
            own_p, bon_p, pos_p = slots_gpu, bonus_tok_gpu, new_pos_gpu
        return self.proposer.draft.propose(own_p, bon_p, pos_p, num_candidates=k_next)[:b].clone()

    def close(self) -> None:
        self.cudagraph.close()
