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
            max_model_len=model.max_len,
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
            # Eager Prefill / Mixed: defer lm_head & greedy/stochastic sampling to `sample_tokens()`
            # (mirrors upstream vLLM and avoids redundant lm_head GEMMs on stochastic steps).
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
        # Pre-warm MRV2 Triton kernels (_apply_write, _prepare_inputs, _post_update) at startup.
        self.req_states.all_token_ids.stage_write(0, 0, [0, 0])
        self.req_states.num_computed_tokens.stage_write_elem(0, 0)
        self.req_states.prefill_len.np[0] = 2
        self.req_states._prefill_len_dirty = True
        self.req_states.apply_staged_writes()
        self.block_tables.stage_groups(0, tuple((0,) for _ in self.block_tables.tables), overwrite_all=True)
        self.block_tables.apply_staged()
        # Warm _prepare_inputs_kernel (prefill branch: base_pos=0 < prefill_len=2).
        self.input_buffers.prepare_inputs_gpu(
            slots=[0],
            offsets=[0],
            counts=[1],
            k_specs=[0],
            active_tokens=1,
            padded_tokens=1,
            all_token_ids_uva=self.req_states.all_token_ids.gpu,
            prefill_len_uva=self.req_states.prefill_len.gpu,
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            draft_tokens_gpu=self.req_states.draft_tokens_gpu,
        )
        # Warm _post_update_kernel specializations (non-final, standard, and DSpark propose-out).
        self.input_buffers.post_update(
            slots=[0],
            counts=[1],
            k_specs=None,
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
        )
        self.input_buffers.post_update(
            slots=[0],
            counts=[1],
            k_specs=None,
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            sampled_tokens=self.input_buffers.zeros_reqs[:1],
            num_sampled=self.input_buffers.ones_reqs[:1],
        )
        self.input_buffers.post_update(
            slots=[0],
            counts=[1],
            k_specs=[0],
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            sampled_tokens=self.input_buffers.zeros_reqs[:1].unsqueeze(1),
            num_sampled=self.input_buffers.ones_reqs[:1],
            return_propose_out=True,
        )
        # Warm _prepare_inputs_kernel (decode branch: base_pos >= prefill_len=2).
        self.input_buffers.prepare_inputs_gpu(
            slots=[0],
            offsets=[0],
            counts=[1],
            k_specs=[0],
            active_tokens=1,
            padded_tokens=1,
            all_token_ids_uva=self.req_states.all_token_ids.gpu,
            prefill_len_uva=self.req_states.prefill_len.gpu,
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            draft_tokens_gpu=self.req_states.draft_tokens_gpu,
        )
        # Reset padding slot 0 cleanly after warmup.
        self.req_states.prefill_len.np[0] = 0
        self.req_states.prefill_len.copy_to_uva()
        self.req_states.num_computed_tokens.gpu[0] = 0
        self.req_states.last_sampled_tokens_gpu[0] = 0
        self.input_buffers.prepare_dummy(self.max_tokens)
        self.cudagraph.capture_all(self._execute_graph_body, sizes=sizes)
        self.warmup_deepgemm_eager_buckets()
        self._warmup_fused_rejection_kernels()
        if self.proposer is not None:
            self.proposer.capture_graphs(
                pool=self.cudagraph.pool,
                shared_expert_stream=self.shared_expert_stream,
            )

    # ------------------------------------------------------------------
    # MRV2 RequestState & BlockTables delta updates (vLLM 0.28.0 mirror)
    # ------------------------------------------------------------------

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Mirror upstream vLLM `GPUModelRunner.finish_requests`:
        # Release Worker `RequestState` slots for both finished AND preempted requests
        # before `add_requests()`, preserving the exact 1:1 `active_slots == len(running)` invariant.
        to_remove = scheduler_output.finished_req_ids
        if scheduler_output.preempted_req_ids:
            to_remove = to_remove.union(scheduler_output.preempted_req_ids)
        for req_id in to_remove:
            slot = self.req_states.remove_request(req_id)
            if slot is not None:
                self.block_tables.release_owner(slot)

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
        for req_id, num_computed in cached.num_computed_tokens.items():
            slot = self.req_states.get_slot(req_id)
            self.req_states.num_computed_tokens_np[slot] = num_computed
            block_ids = cached.new_block_ids.get(req_id)
            if block_ids is not None:
                self.block_tables.stage_groups(slot, block_ids, overwrite_all=False)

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
        max_seq_len_upper_bound = 0
        spec_map = scheduler_output.scheduled_spec_decode_tokens

        for req_id, count in scheduler_output.num_scheduled_tokens.items():
            if count <= 0:
                continue
            slot = self.req_states.get_slot(req_id)
            start = int(self.req_states.num_computed_tokens_np[slot])
            prefill_len = int(self.req_states.prefill_len.np[slot])
            k_spec = len(spec_map.get(req_id, ()))

            # Mirror upstream vLLM: decode iff prompt/prefill boundary has been reached.
            is_decode_req = start >= prefill_len
            if not is_decode_req:
                all_decode = False
                is_final_chunk = (start + count) >= prefill_len
            else:
                is_final_chunk = True

            if is_final_chunk:
                num_final_reqs += 1
            # Optimistic CPU upper bound on post-step seq_len (exact upstream `seq_lens_cpu_upper_bound`).
            max_seq_len_upper_bound = max(max_seq_len_upper_bound, start + count)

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
                )
            )
            offset += count

        return spans, all_decode, num_final_reqs, max_seq_len_upper_bound

    def prepare_inputs(
        self,
        spans: list[ReqSpan],
        batch_desc: BatchExecutionDescriptor,
        max_seq_len_upper_bound: int,
    ) -> InputBatch:
        padded = batch_desc.num_tokens
        if not spans:
            self.input_buffers.prepare_dummy(padded)
            return InputBatch(
                spans=[],
                active_tokens=0,
                padded_tokens=padded,
                uniform_k_spec=0,
                has_prefill=False,
                max_seq_len_upper_bound=0,
            )

        slots: list[int] = []
        offsets: list[int] = []
        counts: list[int] = []
        k_specs: list[int] = []
        has_prefill = False
        k_set: set[int] = set()

        for sp in spans:
            slots.append(sp.slot)
            offsets.append(sp.offset)
            counts.append(sp.count)
            k_specs.append(sp.k_spec)
            k_set.add(sp.k_spec)
            if not sp.is_decode:
                has_prefill = True

        active = spans[-1].offset + spans[-1].count
        self.input_buffers.prepare_inputs_gpu(
            slots=slots,
            offsets=offsets,
            counts=counts,
            k_specs=k_specs,
            active_tokens=active,
            padded_tokens=padded,
            all_token_ids_uva=self.req_states.all_token_ids.gpu,
            prefill_len_uva=self.req_states.prefill_len.gpu,
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            draft_tokens_gpu=self.req_states.draft_tokens_gpu,
        )
        return InputBatch(
            spans=spans,
            active_tokens=active,
            padded_tokens=padded,
            uniform_k_spec=(next(iter(k_set)) if len(k_set) == 1 else None),
            has_prefill=has_prefill,
            max_seq_len_upper_bound=max_seq_len_upper_bound,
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
        self.req_states.apply_staged_writes()
        self.block_tables.apply_staged()

        spans, is_decode, num_final_reqs, max_seq_len_upper_bound = self._analyze_batch(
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

        if num_tokens == 0:
            # Local DP rank had 0 scheduled tokens (e.g. finish_requests cleanup step)
            # while peer DP rank ran a real batch: run unified dummy forward + draft propose.
            self._execute_dummy_forward(batch_desc)
            self._execute_model_state = None
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])

        self.draft_hook = (
            self._draft_hook_fn
            if (batch_desc.dspark_active and self._draft_hook_fn is not None)
            else None
        )
        input_batch = self.prepare_inputs(spans, batch_desc, max_seq_len_upper_bound)
        self._run_target_forward(input_batch, batch_desc)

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
            self._local_logits_valid = True
            self.cudagraph.graphs[batch_desc.graph_bucket].replay()
            self.cudagraph.replays[batch_desc.graph_bucket] += 1
        else:
            reason = "prefill_or_mixed" if not batch_desc.decode_mode else "eager"
            self.cudagraph.eager[reason] += 1
            self._execute_graph_body(
                batch_desc.num_tokens,
                input_batch.max_seq_len_upper_bound >= _C4_INDEXER_SEQ_LEN_THRESHOLD,
                decode=batch_desc.decode_mode,
                force_prefill_a2a=batch_desc.unequal_dp_eager,
                use_prefill_tbo=batch_desc.use_prefill_tbo,
            )

    def _execute_dummy_forward(self, batch_desc: BatchExecutionDescriptor) -> None:
        """Run dummy target forward + EP8 draft propose to stay in lockstep with peer DP."""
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
            uniform_k_spec=0,
            has_prefill=False,
            max_seq_len_upper_bound=0,
        )
        self._run_target_forward(dummy_batch, batch_desc)
        self._run_dummy_draft_propose(batch_desc)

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

        # 1) Advance non-final prefill chunks' GPU computed position in ONE Triton kernel.
        non_final_spans = [sp for sp in spans if not sp.is_final_chunk]
        final_spans = [sp for sp in spans if sp.is_final_chunk]
        if non_final_spans:
            self.input_buffers.post_update(
                slots=[sp.slot for sp in non_final_spans],
                counts=[sp.count for sp in non_final_spans],
                k_specs=None,
                num_computed_gpu=self.req_states.num_computed_tokens.gpu,
                last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            )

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
        stoch_positions = [
            i for i, sp in enumerate(final_spans)
            if not self.req_states.sampling_params[sp.req_id].is_greedy
        ]
        greedy_positions = [
            i for i, sp in enumerate(final_spans)
            if self.req_states.sampling_params[sp.req_id].is_greedy
        ]
        h_src = self.last_hidden(input_batch.active_tokens)

        if contiguous_decode:
            sampled_1d = self.sampled[:b].clone()
        elif batch_desc.decode_mode:
            idx_gpu = self.input_buffers.copy_row_indices_uva(sample_row_indices)
            sampled_1d = self.sampled.index_select(0, idx_gpu)
        else:
            sampled_1d = torch.empty(b, dtype=torch.long, device=self.device)
            if greedy_positions:
                g_rows = [sample_row_indices[i] for i in greedy_positions]
                g_row_gpu = self.input_buffers.copy_row_indices_uva(g_rows)
                g_toks = self.model.greedy(h_src.index_select(0, g_row_gpu))
                if len(greedy_positions) == b:
                    sampled_1d = g_toks
                else:
                    g_pos_gpu = self.input_buffers.copy_positions_uva(greedy_positions)
                    sampled_1d.index_copy_(0, g_pos_gpu, g_toks)

        # Apply stochastic sampling where temperature > 0.
        if stoch_positions:
            tp = get_tp_group()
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
                row_gpu = self.input_buffers.copy_row_indices_uva(rows_for_stoch)
                logits = self.model.compute_logits(h_src.index_select(0, row_gpu))
                tok_st = self.sampler(logits, params_list, gens, tp_group=tp)
                pos_gpu = self.input_buffers.copy_positions_uva(stoch_positions)
                sampled_1d.index_copy_(0, pos_gpu, tok_st)

        # Launch async D2H immediately on output_copy_stream (BEFORE GPU state updates!).
        num_1d = self.input_buffers.ones_reqs[:b]
        async_out = self._launch_async_output(req_ids, sampled_1d.unsqueeze(1), num_1d)

        # Postprocess GPU RequestState in ONE fused Triton kernel (zero CPU sync, zero loop).
        self.input_buffers.post_update(
            slots=[sp.slot for sp in final_spans],
            counts=[sp.count for sp in final_spans],
            k_specs=None,
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            sampled_tokens=sampled_1d,
            num_sampled=num_1d,
        )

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

        # Observe any prefill rows directly on GPU (last `window` tokens per prefill span, ZERO CPU lists!).
        if input_batch.has_prefill:
            win = draft.window
            pf_idx_parts: list[torch.Tensor] = []
            for sp in input_batch.spans:
                if not sp.is_decode and sp.count > 0:
                    keep = min(sp.count, win)
                    start_row = sp.offset + sp.count - keep
                    pf_idx_parts.append(
                        torch.arange(start_row, start_row + keep, dtype=torch.long, device=device)
                    )
            if pf_idx_parts:
                pf_idx = torch.cat(pf_idx_parts) if len(pf_idx_parts) > 1 else pf_idx_parts[0]
                pf_pos = self.input_buffers.positions.index_select(0, pf_idx)
                pf_own = self.input_buffers.owners.index_select(0, pf_idx)
                pf_slot = pf_own * win + (pf_pos % win)
                draft.observe_gpu(pf_idx, pf_pos, pf_slot)

        if b == 0:
            self._run_dummy_draft_propose(batch_desc)
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])

        req_ids = [sp.req_id for sp in final_spans]
        slots_list = [sp.slot for sp in final_spans]
        slots_gpu = self.input_buffers.copy_slots_uva(slots_list)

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
                if batch_desc.decode_mode:
                    target_mat = self.sampled[:active].view(b, stride)
                else:
                    target_mat = self.model.greedy(self.last_hidden(active)).view(b, stride)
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
                if local_l is None and uniform_params.top_k <= 0:
                    local_l = torch.mm(self.last_hidden(active), self.model.lm_head.weight.T)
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
            async_out = self._launch_async_output(req_ids, emitted_gpu, n_emit_gpu)

            # 2) Postprocess GPU RequestState in ONE fused Triton kernel.
            post_out = self.input_buffers.post_update(
                slots=slots_list,
                counts=[sp.count for sp in final_spans],
                k_specs=[sp.k_spec for sp in final_spans],
                num_computed_gpu=self.req_states.num_computed_tokens.gpu,
                last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
                sampled_tokens=emitted_gpu,
                num_sampled=n_emit_gpu,
                return_propose_out=True,
            )
            assert post_out is not None
            new_pos_gpu, bonus_tok_gpu = post_out

            # 3) GPU Observe (only committed positions j < n_emit_gpu[i]).
            base_pos = self.input_buffers.positions[:active].view(b, stride)[:, 0]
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
            next_draft_gpu = self.proposer.propose(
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
            sr_gpu = self.input_buffers.copy_row_indices_uva(stoch_row_indices)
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

        # 2) Compute greedy tokens ONCE for greedy rows on Eager Prefill/Mixed steps,
        #    then fill greedy results + collect decode observe indices.
        if not batch_desc.decode_mode:
            greedy_row_indices: list[int] = []
            for sp in final_spans:
                if self.req_states.sampling_params[sp.req_id].is_greedy:
                    if not sp.is_decode:
                        greedy_row_indices.append(sp.offset + sp.count - 1)
                    else:
                        greedy_row_indices.extend(range(sp.offset, sp.offset + sp.k_spec + 1))
            if greedy_row_indices:
                g_idx = self.input_buffers.copy_row_indices_uva(greedy_row_indices)
                self.sampled.index_copy_(0, g_idx, self.model.greedy(h_src.index_select(0, g_idx)))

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
        async_out = self._launch_async_output(req_ids, emitted_gpu, n_emit_gpu)

        # Observe decode rows in mixed batch (if any).
        if dec_obs_indices:
            draft.observe_gpu(
                torch.cat(dec_obs_indices),
                torch.cat(dec_obs_positions),
                torch.cat(dec_obs_slots),
            )

        post_out = self.input_buffers.post_update(
            slots=slots_list,
            counts=[sp.count for sp in final_spans],
            k_specs=[sp.k_spec for sp in final_spans],
            num_computed_gpu=self.req_states.num_computed_tokens.gpu,
            last_sampled_gpu=self.req_states.last_sampled_tokens_gpu,
            sampled_tokens=emitted_gpu,
            num_sampled=n_emit_gpu,
            return_propose_out=True,
        )
        assert post_out is not None
        new_pos_gpu, bonus_tok_gpu = post_out

        next_draft_gpu = self.proposer.propose(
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

    def _run_dummy_draft_propose(self, batch_desc: BatchExecutionDescriptor) -> None:
        if batch_desc.dspark_active and self.proposer is not None:
            self.proposer.propose_dummy(
                width=batch_desc.draft_width,
                k_next=batch_desc.draft_k_next,
                device=self.device,
            )

    def close(self) -> None:
        self.cudagraph.close()
