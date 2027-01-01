"""DeepSeek-V4-0731 3-stage checkpoint-backed DSpark draft model (TP4/EP8).

Mirrors vLLM's MTP / Eagle draft model pattern while reusing `dsv4_vllm`'s
Phase 1 building blocks (`HyperConnectionLayer`, `DeepseekV4MoE`, `FP8BlockLinear`,
`RMSNorm`, and `ParallelLMHead`). The greedy proposal graph evaluates all Markov
steps for the checkpoint width. Adaptive K slices the resulting token IDs.
"""

from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config.vllm import VllmConfig
from ...distributed.parallel_state import get_tp_group, is_sequence_parallel
from ...kernels.fp8 import unscaled_rope_cache
from ...model_executor.layers.layernorm import RMSNorm
from ...model_executor.layers.linear import FP8BlockLinear
from ...model_executor.layers.mhc import HyperConnectionLayer, apply_hc_head
from ...model_executor.models.deepseek_v4.decoder_layer import DeepseekV4MoE
from ...model_executor.models.deepseek_v4.model import DeepseekV4ForCausalLM
from ...model_executor.models.deepseek_v4.weight_loader import (
    load_layer_weights,
    load_weight_map,
)


def _rotate(x: torch.Tensor, trig: torch.Tensor) -> torch.Tensor:
    pairs = x[..., -64:].float().unflatten(-1, (32, 2))
    cosine, sine = trig.float().chunk(2, -1)
    while cosine.ndim < pairs.ndim - 1:
        cosine, sine = cosine.unsqueeze(-2), sine.unsqueeze(-2)
    a, b = pairs.unbind(-1)
    rotated = torch.stack((a * cosine - b * sine, a * sine + b * cosine), -1)
    return torch.cat((x[..., :-64], rotated.flatten(-2).to(x.dtype)), -1)


class DSparkDraftBlock(nn.Module):
    """Single checkpoint-backed DSpark stage (`mtp.0` / `mtp.1` / `mtp.2`)."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        stage_idx: int,
        num_stages: int,
        max_pos: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        mc = vllm_config.model_config
        tp = get_tp_group()
        mhc_backend = vllm_config.kernel_config.mhc_backend
        self.stage_idx = stage_idx
        self.is_first = stage_idx == 0
        self.is_last = stage_idx == num_stages - 1
        self.hidden_size = mc.hidden_size
        self.head_dim = mc.head_dim
        self.rms_norm_eps = mc.rms_norm_eps
        self.hc_eps = mc.hc_eps
        self.hc_mult = mc.hc_mult
        self.mhc_backend = mhc_backend
        self.heads = mc.num_attention_heads // tp.world_size
        self.groups = mc.o_groups // tp.world_size
        self.o_lora_rank = mc.o_lora_rank

        self.attn_hc = HyperConnectionLayer(
            mc.hidden_size,
            mc.hc_mult,
            mc.rms_norm_eps,
            mc.hc_eps,
            mc.hc_sinkhorn_iters,
            backend=mhc_backend,
        )
        self.ffn_hc = HyperConnectionLayer(
            mc.hidden_size,
            mc.hc_mult,
            mc.rms_norm_eps,
            mc.hc_eps,
            mc.hc_sinkhorn_iters,
            backend=mhc_backend,
        )
        self.wq_a = FP8BlockLinear(mc.hidden_size, mc.q_lora_rank, device=device)
        self.q_norm = RMSNorm(mc.q_lora_rank, eps=mc.rms_norm_eps, device=device)
        self.wq_b = FP8BlockLinear(
            mc.q_lora_rank, self.heads * mc.head_dim, device=device
        )
        self.wkv = FP8BlockLinear(mc.hidden_size, mc.head_dim, device=device)
        self.kv_norm = RMSNorm(mc.head_dim, eps=mc.rms_norm_eps, device=device)
        self.wo_b = FP8BlockLinear(
            self.groups * mc.o_lora_rank, mc.hidden_size, device=device
        )
        self.attn_sink: torch.Tensor | None = None
        self.draft_wo: torch.Tensor | None = None
        self.mlp = DeepseekV4MoE(vllm_config, device)

        # Uncompressed draft attention uses shared unscaled RoPE frequencies across stages.
        self.trig = unscaled_rope_cache(float(mc.hf_config["rope_theta"]), 64, max_pos, device)

        # Stage 0 projects concatenated target layer features into hidden_size.
        self.main_proj: FP8BlockLinear | None = None
        self.main_norm: RMSNorm | None = None
        if self.is_first:
            n_feat = len(mc.hf_config["dspark_target_layer_ids"])
            self.main_proj = FP8BlockLinear(
                n_feat * mc.hidden_size, mc.hidden_size, device=device
            )
            self.main_norm = RMSNorm(
                mc.hidden_size, eps=mc.rms_norm_eps, device=device
            )

        # Final stage owns the mHC head, final norm, and Markov bigram head.
        self.hc_head_fn: torch.Tensor | None = None
        self.hc_head_scale: torch.Tensor | None = None
        self.hc_head_base: torch.Tensor | None = None
        self.norm: RMSNorm | None = None
        self.markov_w1: torch.Tensor | None = None
        self.markov_w2: torch.Tensor | None = None
        if self.is_last:
            self.norm = RMSNorm(mc.hidden_size, eps=mc.rms_norm_eps, device=device)

    def load_stage_weights(
        self,
        model_dir,
        num_routed_experts: int,
        device: torch.device,
        weight_map: dict[str, str],
    ) -> None:
        tensors, local_experts, _ = load_layer_weights(
            model_dir,
            self.stage_idx,
            num_routed_experts,
            device,
            prefix_override=f"mtp.{self.stage_idx}.",
            weight_map=weight_map,
        )
        self.attn_hc.load_tensors(
            tensors["hc_attn_fn"],
            tensors["hc_attn_scale"],
            tensors["hc_attn_base"],
            tensors["attn_norm.weight"],
        )
        self.ffn_hc.load_tensors(
            tensors["hc_ffn_fn"],
            tensors["hc_ffn_scale"],
            tensors["hc_ffn_base"],
            tensors["ffn_norm.weight"],
        )
        self.wq_a.load_fp8_weight(
            tensors["attn.wq_a.weight"], tensors["attn.wq_a.scale"]
        )
        self.q_norm.load_weight(tensors["attn.q_norm.weight"])
        self.wq_b.load_fp8_weight(
            tensors["attn.wq_b.weight"], tensors["attn.wq_b.scale"]
        )
        self.wkv.load_fp8_weight(
            tensors["attn.wkv.weight"], tensors["attn.wkv.scale"]
        )
        self.kv_norm.load_weight(tensors["attn.kv_norm.weight"])
        self.wo_b.load_fp8_weight(
            tensors["attn.wo_b.weight"], tensors["attn.wo_b.scale"]
        )
        self.attn_sink = tensors["attn.attn_sink"]

        raw = tensors.pop("attn.wo_a.weight")
        sf = tensors.pop("attn.wo_a.scale").view(torch.float8_e8m0fnu).float()
        self.draft_wo = (
            (
                raw.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float()
                * sf[:, None, :, None]
            )
            .to(torch.bfloat16)
            .reshape(self.groups, self.o_lora_rank, -1)
        )

        self.mlp.load_layer_tensors(tensors, local_experts)

        if self.is_first:
            assert self.main_proj is not None and self.main_norm is not None
            self.main_proj.load_fp8_weight(
                tensors["main_proj.weight"], tensors["main_proj.scale"]
            )
            self.main_norm.load_weight(tensors["main_norm.weight"])

        if self.is_last:
            assert self.norm is not None
            self.hc_head_fn = tensors["hc_head_fn"]
            self.hc_head_scale = tensors["hc_head_scale"]
            self.hc_head_base = tensors["hc_head_base"]
            self.norm.load_weight(tensors["norm.weight"])
            self.markov_w1 = tensors["markov_head.markov_w1.weight"]
            self.markov_w2 = tensors["markov_head.markov_w2.weight"]

    def draft_kv(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        v = self.kv_norm(self.wkv(x))
        v = _rotate(v, self.trig[positions])
        # Official draft uses 64-element UE8M0 quantization on body + unquantized 64-dim RoPE tail.
        groups = v[:, :-64].reshape(-1, 7, 64).float()
        scale = torch.exp2(
            torch.ceil(
                torch.log2(groups.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0)
            )
        )
        body = (
            (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
        ).to(v.dtype)
        return torch.cat((body.flatten(1), v[:, -64:]), -1)


class DSparkDraftModel(nn.Module):
    """Pure 3-stage DSpark draft model mirroring `vllm/models/deepseek_v4/nvidia/dspark.py`.

    Owns ONLY draft stage weights, the 128-token sliding-window draft KV cache, and pure
    tensor forward methods (`precompute_and_store_context_kv`, `forward_logits`,
    `propose_greedy_all_width`). CUDA Graph capture, observe scheduling, and MRV2 batch
    integration live in `DSparkSpeculator`.
    """

    def __init__(
        self,
        target_model: DeepseekV4ForCausalLM,
        vllm_config: VllmConfig,
        *,
        candidates: int,
        max_batch: int,
        verifier: str = "block",
    ) -> None:
        super().__init__()
        self.target_model = target_model
        self.vllm_config = vllm_config
        mc = vllm_config.model_config
        self.device = target_model.device
        self.width = int(mc.hf_config["dspark_block_size"])
        self.noise_token_id = int(mc.hf_config["dspark_noise_token_id"])
        self.target_layers = tuple(int(i) for i in mc.hf_config["dspark_target_layer_ids"])
        self.window = int(mc.hf_config["sliding_window"])
        if not 1 <= candidates <= self.width or not 1 <= max_batch <= target_model.max_requests:
            raise ValueError(
                f"invalid DSpark candidates={candidates} (width={self.width}) or max_batch={max_batch}"
            )
        if verifier not in ("serial", "block"):
            raise ValueError(f"expected serial or block verifier, got {verifier!r}")
        self.candidates = candidates
        self.max_batch = max_batch
        self.verifier = verifier

        num_stages = len(mc.compress_ratios) - mc.num_hidden_layers
        max_pos = target_model.max_len + self.width + 1
        weight_map = load_weight_map(mc.model_path)
        blocks: list[DSparkDraftBlock] = []
        for stage_idx in range(num_stages):
            blk = DSparkDraftBlock(
                vllm_config, stage_idx, num_stages, max_pos, self.device
            )
            blk.load_stage_weights(
                mc.model_path, mc.n_routed_experts, self.device, weight_map
            )
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)
        torch.cuda.empty_cache()

        # 128-token ring draft KV cache: [num_stages, max_requests + 1, window, head_dim]
        self.cache = torch.zeros(
            (len(self.blocks), target_model.max_requests + 1, self.window, mc.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )

        # A load-induced OFF interval skips observation. Old ring entries may
        # then refer to an earlier position or an entirely different request.
        self.context_valid = torch.zeros(
            (target_model.max_requests + 1, self.window), dtype=torch.bool, device=self.device
        )

    def precompute_and_store_context_kv(
        self,
        aux_hidden_states: torch.Tensor,
        idx: torch.Tensor,
        pos: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        """Project target aux hidden states into draft context KV and scatter into ring cache."""
        self.context_valid.view(-1).index_fill_(0, slots, True)
        features = aux_hidden_states.index_select(0, idx).flatten(1)
        b0 = self.blocks[0]
        assert b0.main_proj is not None and b0.main_norm is not None
        main = b0.main_norm(b0.main_proj(features))
        for blk, kv in zip(self.blocks, self.cache):
            kv.flatten(0, 1).index_copy_(0, slots, blk.draft_kv(main, pos))

    def forward_logits(
        self,
        owners: torch.Tensor,
        anchors: torch.Tensor,
        positions: torch.Tensor,
        *,
        shared_expert_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Run 3-stage parallel draft backbone and return local-TP-sharded float32 logits `[B, W, V_shard]`."""
        mc = self.vllm_config.model_config
        tp = get_tp_group()
        use_sp = is_sequence_parallel()
        device = self.device
        n = len(owners)
        width = self.width
        rows = n * width

        ids = torch.full((n, width), self.noise_token_id, dtype=torch.long, device=device)
        ids[:, 0] = anchors
        pos = (
            positions[:, None] + torch.arange(width, device=device, dtype=torch.long)
        ).flatten()

        x = self.target_model.embed_input_ids(ids.flatten())
        local_ids = tp.shard_tokens(ids.flatten()) if use_sp else ids.flatten()
        h = x[:, None, :].expand(-1, mc.hc_mult, -1).contiguous()

        invalid = torch.arange(self.window, device=device)[None, :] >= positions[:, None]
        invalid |= ~self.context_valid.index_select(0, owners)
        side = shared_expert_stream if rows <= 128 else None
        group_ep = use_sp and rows <= 32
        scale = float(mc.head_dim) ** -0.5

        for blk, history in zip(self.blocks, self.cache):
            post, mix, x = blk.attn_hc.pre(h)
            full = tp.gather_tokens(x, rows) if use_sp else x
            q = blk.q_norm(blk.wq_a(full))
            q = blk.wq_b(q).view(rows, blk.heads, mc.head_dim)
            q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + mc.rms_norm_eps)
            q = _rotate(q, blk.trig[pos]).view(n, width * blk.heads, mc.head_dim)
            kv = torch.cat(
                (history[owners], blk.draft_kv(full, pos).view(n, width, mc.head_dim)),
                dim=1,
            )
            logits = (
                torch.bmm(q, kv.transpose(1, 2))
                .float()
                .view(n, width, blk.heads, -1)
                * scale
            )
            logits[..., : self.window].masked_fill_(
                invalid[:, None, None, :], -torch.inf
            )
            assert blk.attn_sink is not None and blk.draft_wo is not None
            sink = blk.attn_sink.view(1, 1, -1, 1).expand(n, width, -1, -1)
            prob = torch.cat((logits, sink), -1).softmax(-1)[..., :-1].to(kv.dtype)
            out = torch.bmm(
                prob.view(n, width * blk.heads, -1), kv
            ).view(rows, blk.heads, mc.head_dim)
            trig = blk.trig[pos]
            inv = torch.cat((trig[:, :32], -trig[:, 32:]), -1)
            o = _rotate(out, inv).reshape(rows, blk.groups, -1)
            o = torch.einsum("ngd,grd->ngr", o, blk.draft_wo)
            att = blk.wo_b(o.flatten(1))
            att = tp.reduce_scatter_tokens(att) if use_sp else tp.all_reduce(att)

            if self.vllm_config.kernel_config.fuse_mhc_fp8:
                h, post, mix, x, ffn_fp8 = blk.ffn_hc.bridge_with_fp8(att, h, post, mix)
            else:
                h, post, mix, x = blk.ffn_hc.bridge(att, h, post, mix)
                ffn_fp8 = None
            ffn = blk.mlp(
                x,
                local_ids,
                shared_expert_stream=side,
                group_ep_all_gather=group_ep,
                fp8_input=ffn_fp8,
            )
            h = blk.ffn_hc.post(ffn, h, post, mix)

        last = self.blocks[-1]
        assert (
            last.hc_head_fn is not None
            and last.hc_head_scale is not None
            and last.hc_head_base is not None
            and last.norm is not None
        )
        out = h.new_empty((len(h), h.size(-1)))
        apply_hc_head(
            h,
            last.hc_head_fn,
            last.hc_head_scale,
            last.hc_head_base,
            out,
            mc.rms_norm_eps,
            mc.hc_eps,
            mc.hc_mult,
            backend=last.mhc_backend,
        )
        out = last.norm(out)
        if use_sp:
            out = tp.gather_tokens(out, rows)
        return torch.mm(
            out, self.target_model.lm_head.weight.T, out_dtype=torch.float32
        ).view(n, width, -1)

    def propose_greedy_all_width(
        self,
        owners: torch.Tensor,
        anchors: torch.Tensor,
        positions: torch.Tensor,
        *,
        shared_expert_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Compute greedy proposals for all `self.width` sequential Markov steps."""
        local_logits = self.forward_logits(
            owners, anchors, positions, shared_expert_stream=shared_expert_stream
        )
        last = self.blocks[-1]
        assert last.markov_w1 is not None and last.markov_w2 is not None
        token = anchors
        proposed: list[torch.Tensor] = []
        for j in range(self.width):
            embed = F.embedding(token, last.markov_w1)
            bias = torch.mm(embed, last.markov_w2.T, out_dtype=torch.float32)
            token = self.target_model.lm_head.greedy_from_shard(
                local_logits[:, j] + bias
            )
            proposed.append(token)
        return torch.stack(proposed, dim=1)
