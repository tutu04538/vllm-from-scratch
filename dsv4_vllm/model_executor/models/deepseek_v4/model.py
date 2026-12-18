"""DeepseekV4Model and DeepseekV4ForCausalLM mirroring `vllm/models/deepseek_v4/nvidia/model.py`."""

from __future__ import annotations

import torch
import torch.nn as nn

from ....config.vllm import VllmConfig
from ....distributed.parallel_state import (
    get_ep_group,
    get_tp_group,
    is_sequence_parallel,
)
from ...layers.layernorm import RMSNorm
from ...layers.mhc import apply_hc_head
from ...layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from .decoder_layer import DeepseekV4DecoderLayer
from .kv_cache import AttentionMetadata, LayerKVCache, UnifiedKVCachePool
from .weight_loader import load_layer_weights, load_top_level_tensor, load_weight_map


class DeepseekV4Model(nn.Module):
    """43-layer DeepSeek-V4 transformer backbone mirroring `vllm/.../model.py::DeepseekV4Model`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        layer_indices: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        mc = vllm_config.model_config
        self.device = device
        self.hc_mult = mc.hc_mult
        self.hc_eps = mc.hc_eps
        self.rms_norm_eps = mc.rms_norm_eps
        self.mhc_backend = vllm_config.kernel_config.mhc_backend

        self.embed_tokens = VocabParallelEmbedding(
            mc.vocab_size, mc.hidden_size, device=device
        )
        indices = (
            list(range(mc.num_hidden_layers))
            if layer_indices is None
            else list(layer_indices)
        )
        self.layer_indices = indices
        self.layers = nn.ModuleList(
            [DeepseekV4DecoderLayer(vllm_config, idx, device) for idx in indices]
        )
        self.norm = RMSNorm(mc.hidden_size, eps=mc.rms_norm_eps)
        self.hc_head_fn: torch.Tensor | None = None
        self.hc_head_scale: torch.Tensor | None = None
        self.hc_head_base: torch.Tensor | None = None

    def load_weights(self) -> dict[str, list[str]]:
        mc = self.vllm_config.model_config
        model_dir = mc.model_path
        index = load_weight_map(model_dir)
        loaded: set[str] = set()

        self.embed_tokens.weight = nn.Parameter(
            load_top_level_tensor(
                model_dir, "embed.weight", self.device, shard_vocab=True, weight_map=index
            ),
            requires_grad=False,
        )
        self.norm.weight = nn.Parameter(
            load_top_level_tensor(
                model_dir, "norm.weight", self.device, weight_map=index
            ),
            requires_grad=False,
        )
        self.hc_head_fn = load_top_level_tensor(
            model_dir, "hc_head_fn", self.device, weight_map=index
        )
        self.hc_head_scale = load_top_level_tensor(
            model_dir, "hc_head_scale", self.device, weight_map=index
        )
        self.hc_head_base = load_top_level_tensor(
            model_dir, "hc_head_base", self.device, weight_map=index
        )
        loaded.update(
            {"embed.weight", "norm.weight", "hc_head_fn", "hc_head_scale", "hc_head_base"}
        )

        for layer in self.layers:
            tensors, local_experts, names = load_layer_weights(
                model_dir,
                layer.layer_idx,
                mc.n_routed_experts,
                self.device,
                weight_map=index,
            )
            layer.load_layer_tensors(tensors, local_experts)
            loaded.update(names)

        return {"loaded": sorted(loaded)}

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        attn_meta: AttentionMetadata,
        kv_caches: list[LayerKVCache],
        *,
        draft_hook=None,
    ) -> torch.Tensor:
        tp = get_tp_group()
        use_sp = is_sequence_parallel()
        rows = len(input_ids)

        first = self.embed_tokens(input_ids)
        not_sp_padding: torch.Tensor | None = None
        if use_sp:
            ids = tp.shard_tokens(input_ids)
            if rows % tp.world_size:
                row_offset = tp.rank_in_group * len(ids)
                not_sp_padding = (
                    torch.arange(len(ids), device=ids.device) + row_offset
                ) < rows
        else:
            ids = input_ids

        residual = first[:, None, :].expand(-1, self.hc_mult, -1).contiguous()
        ffn: torch.Tensor | None = None
        post: torch.Tensor | None = None
        mix: torch.Tensor | None = None

        for layer, kv_cache in zip(self.layers, kv_caches):
            residual, ffn, post, mix = layer(
                residual,
                ffn,
                post,
                mix,
                ids,
                attn_meta,
                kv_cache,
                rows,
                not_sp_padding=not_sp_padding,
            )
            if draft_hook is not None:
                draft_hook(layer, ffn, residual, post, mix, rows)

        assert ffn is not None and post is not None and mix is not None
        hidden = self.layers[-1].ffn_hc.post(ffn, residual, post, mix)
        out = first.new_empty(first.shape)
        assert (
            self.hc_head_fn is not None
            and self.hc_head_scale is not None
            and self.hc_head_base is not None
        )
        apply_hc_head(
            hidden,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            out,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_mult,
            backend=self.mhc_backend,
        )
        normalized = self.norm(out)
        return tp.gather_tokens(normalized, rows) if use_sp else normalized

    def _finish_head(
        self,
        ffn: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        mix: torch.Tensor,
        out_shape: tuple[int, ...],
        rows: int,
    ) -> torch.Tensor:
        tp = get_tp_group()
        use_sp = is_sequence_parallel()
        hidden = self.layers[-1].ffn_hc.post(ffn, residual, post, mix)
        out = ffn.new_empty(out_shape)
        assert (
            self.hc_head_fn is not None
            and self.hc_head_scale is not None
            and self.hc_head_base is not None
        )
        apply_hc_head(
            hidden,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            out,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_mult,
            backend=self.mhc_backend,
        )
        normalized = self.norm(out)
        return tp.gather_tokens(normalized, rows) if use_sp else normalized

    @torch.inference_mode()
    def forward_tbo(
        self,
        ids_a: torch.Tensor,
        meta_a: AttentionMetadata,
        ids_b: torch.Tensor,
        meta_b: AttentionMetadata,
        kv_caches: list[LayerKVCache],
        tbo_stream: torch.cuda.Stream,
        *,
        draft_hook=None,
    ) -> torch.Tensor:
        """Static dual-stream CUDA-Graph Two-Batch Overlap (TBO) for PCIe 8x5090.

        Overlaps Micro-batch A's Attention/TP with Micro-batch B's MoE/EP (and vice versa)
        across all 43 layers inside a single captured CUDA Graph using strict event
        handshakes so Marlin workspace and KV slot-0 padding writes are 100% race-free
        and bit-exact vs `forward()`.
        """
        tp = get_tp_group()
        use_sp = is_sequence_parallel()
        rows_a = len(ids_a)
        rows_b = len(ids_b)
        main = torch.cuda.current_stream(self.device)

        first_a = self.embed_tokens(ids_a)
        local_ids_a = tp.shard_tokens(ids_a) if use_sp else ids_a
        res_a = first_a[:, None, :].expand(-1, self.hc_mult, -1).contiguous()
        ffn_a: torch.Tensor | None = None
        post_a: torch.Tensor | None = None
        mix_a: torch.Tensor | None = None

        ev_start = main.record_event()
        tbo_stream.wait_event(ev_start)
        with torch.cuda.stream(tbo_stream):
            first_b = self.embed_tokens(ids_b)
            local_ids_b = tp.shard_tokens(ids_b) if use_sp else ids_b
            res_b = first_b[:, None, :].expand(-1, self.hc_mult, -1).contiguous()
            ffn_b: torch.Tensor | None = None
            post_b: torch.Tensor | None = None
            mix_b: torch.Tensor | None = None
            att_b: torch.Tensor | None = None
        ev_b_ready = tbo_stream.record_event()

        ev_b_mlp = ev_b_ready
        ev_b_attn = ev_b_ready
        hook_layers = getattr(draft_hook, "target_layers", None) if draft_hook is not None else None
        hook_states_a: list[tuple[DeepseekV4DecoderLayer, torch.Tensor]] = []
        hook_states_b: list[tuple[DeepseekV4DecoderLayer, torch.Tensor]] = []

        for idx, (layer, kv_cache) in enumerate(zip(self.layers, kv_caches)):
            # Stage 1: Launch zero-sync Attn(A, l) FIRST on main, then MoE(B, l-1) on tbo_stream
            # so PrefillFP8All2All's 1-sync overlaps 100% with Attn(A, l)!
            main.wait_event(ev_b_attn)
            res_a, post_a, mix_a, att_a = layer.forward_attn(
                res_a, ffn_a, post_a, mix_a, meta_a, kv_cache, rows_a
            )
            ev_a_attn = main.record_event()

            if idx > 0:
                prev_layer = self.layers[idx - 1]
                with torch.cuda.stream(tbo_stream):
                    assert att_b is not None and post_b is not None and mix_b is not None
                    res_b, ffn_b, post_b, mix_b = prev_layer.forward_mlp(
                        att_b, res_b, post_b, mix_b, local_ids_b, meta_b
                    )
                    if draft_hook is not None and (
                        hook_layers is None or prev_layer.layer_idx in hook_layers
                    ):
                        hook_states_b.append(
                            (prev_layer, prev_layer.ffn_hc.post(ffn_b, res_b, post_b, mix_b).mean(dim=1))
                        )
                ev_b_mlp = tbo_stream.record_event()

            # Stage 2: Launch zero-sync Attn(B, l) FIRST on tbo_stream, then MoE(A, l) on main!
            tbo_stream.wait_event(ev_a_attn)
            with torch.cuda.stream(tbo_stream):
                res_b, post_b, mix_b, att_b = layer.forward_attn(
                    res_b, ffn_b, post_b, mix_b, meta_b, kv_cache, rows_b
                )
            ev_b_attn = tbo_stream.record_event()

            main.wait_event(ev_b_mlp)
            res_a, ffn_a, post_a, mix_a = layer.forward_mlp(
                att_a, res_a, post_a, mix_a, local_ids_a, meta_a
            )
            if draft_hook is not None and (
                hook_layers is None or layer.layer_idx in hook_layers
            ):
                hook_states_a.append(
                    (layer, layer.ffn_hc.post(ffn_a, res_a, post_a, mix_a).mean(dim=1))
                )
            ev_a_mlp = main.record_event()
            tbo_stream.wait_event(ev_a_mlp)

        # Epilogue: alt finishes final MoE(B, L-1) + head(B) || main finishes head(A)
        with torch.cuda.stream(tbo_stream):
            assert att_b is not None and post_b is not None and mix_b is not None
            last_layer = self.layers[-1]
            res_b, ffn_b, post_b, mix_b = last_layer.forward_mlp(
                att_b, res_b, post_b, mix_b, local_ids_b, meta_b
            )
            if draft_hook is not None and (
                hook_layers is None or last_layer.layer_idx in hook_layers
            ):
                hook_states_b.append(
                    (last_layer, last_layer.ffn_hc.post(ffn_b, res_b, post_b, mix_b).mean(dim=1))
                )
            out_b = self._finish_head(ffn_b, res_b, post_b, mix_b, first_b.shape, rows_b)
        ev_b_done = tbo_stream.record_event()

        assert ffn_a is not None and post_a is not None and mix_a is not None
        out_a = self._finish_head(ffn_a, res_a, post_a, mix_a, first_a.shape, rows_a)

        main.wait_event(ev_b_done)
        out_b.record_stream(main)
        if draft_hook is not None:
            # Run TP gather for the 3 DSpark target layers strictly on main stream (zero concurrent tp_group!)
            for layer_h, st_a in hook_states_a:
                draft_hook(layer_h, None, None, None, None, rows_a, offset=0, precomputed_state=st_a)
            for layer_h, st_b in hook_states_b:
                st_b.record_stream(main)
                draft_hook(layer_h, None, None, None, None, rows_b, offset=rows_a, precomputed_state=st_b)
        return torch.cat((out_a, out_b), dim=0)


class DeepseekV4ForCausalLM(nn.Module):
    """Top-level causal LM mirroring `vllm/models/deepseek_v4/nvidia/model.py::DeepseekV4ForCausalLM`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        layer_indices: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        mc = vllm_config.model_config
        self.device = device
        self.max_len = mc.max_model_len
        self.max_requests = vllm_config.scheduler_config.max_num_seqs

        self.model = DeepseekV4Model(
            vllm_config, device, layer_indices=layer_indices
        )
        self.lm_head = ParallelLMHead(mc.vocab_size, mc.hidden_size, device=device)
        self.kv_pool: UnifiedKVCachePool | None = None
        self.kv_caches: list[LayerKVCache] = []
        self.audit: dict[str, list[str]] = {}

    def load_weights(self) -> dict[str, list[str]]:
        mc = self.vllm_config.model_config
        model_dir = mc.model_path
        index = load_weight_map(model_dir)
        res = self.model.load_weights()
        loaded = set(res["loaded"])
        self.lm_head.weight = nn.Parameter(
            load_top_level_tensor(
                model_dir, "head.weight", self.device, shard_vocab=True, weight_map=index
            ),
            requires_grad=False,
        )
        loaded.add("head.weight")

        # Audit full-model coverage when all 43 layers are loaded.
        if len(self.model.layers) == mc.num_hidden_layers:
            local_experts = get_ep_group().local_expert_range(mc.n_routed_experts)
            ignored = {k for k in index if k.startswith("mtp.")}
            remote = {
                k
                for k in index
                if k.startswith("layers.")
                and ".ffn.experts." in k
                and int(k.split(".ffn.experts.")[1].split(".")[0]) not in local_experts
            }
            self.audit = {
                "loaded": sorted(loaded),
                "draft": sorted(ignored),
                "other_ranks": sorted(remote),
                "missing": sorted(loaded - set(index)),
                "unexpected": sorted(set(index) - loaded - ignored - remote),
            }
            if self.audit["missing"] or self.audit["unexpected"]:
                raise ValueError(
                    f"Checkpoint coverage mismatch: missing={len(self.audit['missing'])}, "
                    f"unexpected={len(self.audit['unexpected'])}"
                )
        torch.cuda.empty_cache()
        return self.audit

    def layer_compress_ratios(self) -> list[int]:
        mc = self.vllm_config.model_config
        return [mc.compress_ratios[layer.layer_idx] for layer in self.model.layers]

    def allocate_kv_caches(
        self,
        num_blocks: int,
        *,
        max_batch_tokens: int = 2048,
    ) -> list[LayerKVCache]:
        del max_batch_tokens  # Unified BlockPool no longer depends on max_batch_tokens!
        self.kv_pool = UnifiedKVCachePool(
            num_blocks, self.layer_compress_ratios(), self.device
        )
        self.kv_caches = self.kv_pool.layer_caches
        return self.kv_caches

    def free_kv_caches(self) -> None:
        self.kv_caches = []
        self.kv_pool = None

    def cache_bytes(self) -> dict[str, int]:
        assert self.kv_pool is not None
        return {
            "total": self.kv_pool.total_bytes(),
            "bytes_per_block": self.kv_pool.config.bytes_per_block,
            "num_blocks": self.kv_pool.config.num_blocks,
        }

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        attn_meta: AttentionMetadata,
        kv_caches: list[LayerKVCache] | None = None,
        *,
        draft_hook=None,
    ) -> torch.Tensor:
        caches = self.kv_caches if kv_caches is None else kv_caches
        return self.model(input_ids, attn_meta, caches, draft_hook=draft_hook)

    @torch.inference_mode()
    def forward_tbo(
        self,
        ids_a: torch.Tensor,
        meta_a: AttentionMetadata,
        ids_b: torch.Tensor,
        meta_b: AttentionMetadata,
        tbo_stream: torch.cuda.Stream,
        kv_caches: list[LayerKVCache] | None = None,
        *,
        draft_hook=None,
    ) -> torch.Tensor:
        caches = self.kv_caches if kv_caches is None else kv_caches
        return self.model.forward_tbo(
            ids_a, meta_a, ids_b, meta_b, caches, tbo_stream, draft_hook=draft_hook
        )

    @torch.inference_mode()
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head.compute_logits(hidden_states)

    @torch.inference_mode()
    def greedy(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head.greedy(hidden_states)
