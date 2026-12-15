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
from .kv_cache import AttentionMetadata, LayerKVCache
from .layout import DEFAULT_PREFILL_TOKEN_BUDGET, CacheLayout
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
        self.layout: CacheLayout | None = None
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

    def allocate_kv_caches(
        self,
        num_blocks: int,
        *,
        max_batch_tokens: int = DEFAULT_PREFILL_TOKEN_BUDGET,
    ) -> list[LayerKVCache]:
        mc = self.vllm_config.model_config
        self.layout = CacheLayout(
            num_blocks, self.max_requests, self.max_len, max_batch_tokens
        )
        self.kv_caches = [
            LayerKVCache(self.layout, mc.compress_ratios[layer.layer_idx], self.device)
            for layer in self.model.layers
        ]
        return self.kv_caches

    def cache_bytes(self) -> dict[str, int]:
        assert self.layout is not None
        mc = self.vllm_config.model_config
        ratios = [mc.compress_ratios[layer.layer_idx] for layer in self.model.layers]
        return self.layout.sizes(ratios)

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
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head.compute_logits(hidden_states)

    @torch.inference_mode()
    def greedy(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head.greedy(hidden_states)
