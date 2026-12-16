"""DeepSeek-V4-0731 3-stage checkpoint-backed DSpark draft model (TP4/EP8).

Mirrors vLLM's MTP / Eagle draft model pattern while reusing `dsv4_vllm`'s
Phase 1 building blocks (`HyperConnectionLayer`, `DeepseekV4MoE`, `FP8BlockLinear`,
`RMSNorm`, and `ParallelLMHead`). Supports both:
- Greedy CUDA-Graph drafting (always evaluates all `width=4` Markov steps in one
  graph so Phase 4 adaptive-K simply slices `[:, :k]` with zero extra graphs),
- Stochastic drafting (`logits_graphs` + TP4 vocab gather + `prepare_probs` for
  lossless rejection sampling).
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ...config.vllm import VllmConfig
from ...distributed.parallel_state import get_tp_group, is_sequence_parallel
from ...model_executor.layers.layernorm import RMSNorm
from ...model_executor.layers.linear import FP8BlockLinear
from ...model_executor.layers.mhc import HyperConnectionLayer, apply_hc_head
from ...model_executor.models.deepseek_v4.decoder_layer import DeepseekV4MoE
from ...model_executor.models.deepseek_v4.model import DeepseekV4ForCausalLM
from ...model_executor.models.deepseek_v4.weight_loader import (
    load_layer_weights,
    load_weight_map,
)
from ...sampling_params import SamplingParams
from ..sample.sampler import prepare_probs


def _rotate(x: torch.Tensor, trig: torch.Tensor) -> torch.Tensor:
    pairs = x[..., -64:].float().unflatten(-1, (32, 2))
    cosine, sine = trig.float().chunk(2, -1)
    while cosine.ndim < pairs.ndim - 1:
        cosine, sine = cosine.unsqueeze(-2), sine.unsqueeze(-2)
    a, b = pairs.unbind(-1)
    rotated = torch.stack((a * cosine - b * sine, a * sine + b * cosine), -1)
    return torch.cat((x[..., :-64], rotated.flatten(-2).to(x.dtype)), -1)


def _draft_buckets(limit: int, candidates: tuple[int, ...]) -> tuple[int, ...]:
    base = [s for s in candidates if s <= limit]
    if limit not in base:
        base.append(limit)
    return tuple(sorted(set(base)))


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

        # Uncompressed draft attention uses unscaled RoPE frequencies.
        rope_theta = float(mc.hf_config["rope_theta"])
        freq = 1.0 / (
            rope_theta ** (torch.arange(0, 64, 2, device=device).float() / 64)
        )
        phase = torch.outer(torch.arange(max_pos, device=device).float(), freq)
        self.trig = torch.cat((phase.cos(), phase.sin()), -1)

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


class DSparkDraftModel:
    """3-stage DSpark speculative drafter with dual CUDA-Graph capture."""

    def __init__(
        self,
        target_model: DeepseekV4ForCausalLM,
        vllm_config: VllmConfig,
        *,
        candidates: int,
        max_batch: int,
        verifier: str = "block",
    ) -> None:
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
        self.blocks: list[DSparkDraftBlock] = []
        for stage_idx in range(num_stages):
            blk = DSparkDraftBlock(
                vllm_config, stage_idx, num_stages, max_pos, self.device
            )
            blk.load_stage_weights(
                mc.model_path, mc.n_routed_experts, self.device, weight_map
            )
            self.blocks.append(blk)
        torch.cuda.empty_cache()

        # Sliding-window draft KV cache: [num_stages, max_requests + 1, window, head_dim]
        self.cache = torch.zeros(
            (len(self.blocks), target_model.max_requests + 1, self.window, mc.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.features: torch.Tensor | None = None

        # CUDA graph registries
        self.shared_expert_stream: torch.cuda.Stream | None = None
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_inputs: dict[int, torch.Tensor] = {}
        self.graph_outputs: dict[int, torch.Tensor] = {}
        self.logits_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.logits_graph_inputs: dict[int, torch.Tensor] = {}
        self.logits_graph_outputs: dict[int, torch.Tensor] = {}
        self.graph_sizes: tuple[int, ...] = ()

        self.observe_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.observe_inputs_map: dict[int, torch.Tensor] = {}
        self.observe_sizes: tuple[int, ...] = ()

        self._propose_cpu: torch.Tensor | None = None
        self.propose_host: torch.Tensor | None = None
        self._observe_cpu: torch.Tensor | None = None
        self._observe_pad_slots: torch.Tensor | None = None

    def bind(self, max_tokens: int) -> None:
        self.features = torch.empty(
            (max_tokens, len(self.target_layers), self.vllm_config.model_config.hidden_size),
            dtype=torch.bfloat16,
            device=self.device,
        )

    def make_target_hook(self) -> Callable:
        """Return a `draft_hook` callback for `DeepseekV4Model.forward`."""
        layer_to_slot = {lid: i for i, lid in enumerate(self.target_layers)}

        def _hook(layer, ffn, residual, post, mix, rows) -> None:
            slot = layer_to_slot.get(layer.layer_idx)
            if slot is None or self.features is None:
                return
            state = layer.ffn_hc.post(ffn, residual, post, mix).mean(dim=1)
            if is_sequence_parallel():
                state = get_tp_group().gather_tokens(state, rows)
            self.features[:rows, slot].copy_(state)

        return _hook

    def _store(
        self, idx: torch.Tensor, pos: torch.Tensor, slots: torch.Tensor
    ) -> None:
        assert self.features is not None
        features = self.features.index_select(0, idx).flatten(1)
        b0 = self.blocks[0]
        assert b0.main_proj is not None and b0.main_norm is not None
        main = b0.main_norm(b0.main_proj(features))
        for blk, kv in zip(self.blocks, self.cache):
            kv.flatten(0, 1).index_copy_(0, slots, blk.draft_kv(main, pos))

    @torch.inference_mode()
    def observe(
        self,
        indices: list[int] | range,
        owners: list[int],
        positions: list[int],
    ) -> None:
        """Write only committed target rows into the draft sliding window."""
        if not indices:
            return
        window = self.window
        idx_list = list(indices)
        n_in = len(idx_list)
        if n_in > window:
            # Fast tail-window selection: in chunked prefill, each owner's tokens are contiguous
            # and strictly increasing in position, so only the last `window` tokens per run matter.
            new_idx: list[int] = []
            new_pos: list[int] = []
            new_slot: list[int] = []
            run_start = 0
            while run_start < n_in:
                cur_o = owners[run_start]
                run_end = run_start + 1
                while run_end < n_in and owners[run_end] == cur_o:
                    run_end += 1
                keep_from = max(run_start, run_end - window)
                base_slot = cur_o * window
                for k_i in range(keep_from, run_end):
                    p_val = positions[k_i]
                    new_idx.append(idx_list[k_i])
                    new_pos.append(p_val)
                    new_slot.append(base_slot + (p_val % window))
                run_start = run_end
            idx_list = new_idx
            pos_list = new_pos
            slot_list = new_slot
        else:
            pos_list = list(positions)
            slot_list = [o * window + (p % window) for o, p in zip(owners, pos_list)]

        n = len(idx_list)
        at = bisect_left(self.observe_sizes, n) if self.observe_sizes else -1
        if 0 <= at < len(self.observe_sizes):
            bucket = self.observe_sizes[at]
            cpu = self._observe_cpu
            assert cpu is not None and self._observe_pad_slots is not None
            cpu[0, :n] = torch.tensor(idx_list, dtype=torch.long)
            cpu[1, :n] = torch.tensor(pos_list, dtype=torch.long)
            cpu[2, :n] = torch.tensor(slot_list, dtype=torch.long)
            if n < bucket:
                cpu[0, n:bucket].zero_()
                cpu[1, n:bucket].zero_()
                cpu[2, n:bucket].copy_(self._observe_pad_slots[n:bucket])
            self.observe_inputs_map[bucket].copy_(cpu[:, :bucket], non_blocking=True)
            self.observe_graphs[bucket].replay()
        else:
            idx_t = torch.tensor(idx_list, device=self.device, dtype=torch.long)
            pos_t = torch.tensor(pos_list, device=self.device, dtype=torch.long)
            slot_t = torch.tensor(slot_list, device=self.device, dtype=torch.long)
            self._store(idx_t, pos_t, slot_t)

    def _forward_logits(
        self,
        owners: torch.Tensor,
        anchors: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        tp = get_tp_group()
        use_sp = is_sequence_parallel()
        device = self.device
        mc = self.vllm_config.model_config
        width = self.width
        n = int(owners.size(0))
        rows = n * width

        ids = torch.full(
            (n, width), self.noise_token_id, dtype=torch.long, device=device
        )
        ids[:, 0] = anchors
        offsets = torch.arange(width, device=device)
        pos = (positions[:, None] + offsets).flatten()

        x = self.target_model.model.embed_tokens(ids.flatten())
        local_ids = tp.shard_tokens(ids.flatten()) if use_sp else ids.flatten()
        h = x[:, None, :].expand(-1, mc.hc_mult, -1).contiguous()

        invalid = torch.arange(self.window, device=device)[None, :] >= positions[:, None]
        side = self.shared_expert_stream if rows <= 128 else None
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

    def _propose_all_width(
        self,
        owners: torch.Tensor,
        anchors: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute greedy proposals for all `self.width` Markov positions."""
        local_logits = self._forward_logits(owners, anchors, positions)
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

    @torch.inference_mode()
    def capture_graphs(
        self,
        *,
        pool=None,
        shared_expert_stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.shared_expert_stream = shared_expert_stream
        device = self.device
        max_obs = min(self.window, (self.width + 1) * self.max_batch)
        self.observe_sizes = _draft_buckets(
            max_obs, (self.candidates + 1, 8, 16, 32, 64, 128)
        )
        self._observe_cpu = torch.zeros(
            (3, self.observe_sizes[-1]), dtype=torch.long, pin_memory=True
        )
        self._observe_pad_slots = torch.arange(self.observe_sizes[-1], dtype=torch.long)
        for bucket in sorted(self.observe_sizes, reverse=True):
            buf = torch.zeros((3, bucket), device=device, dtype=torch.long)
            buf[2] = torch.arange(bucket, device=device, dtype=torch.long)
            self._store(*buf.unbind())
            torch.cuda.synchronize(device)
            g = torch.cuda.CUDAGraph()
            ctx = torch.cuda.graph(g, pool=pool) if pool is not None else torch.cuda.graph(g)
            with ctx:
                self._store(*buf.unbind())
            self.observe_inputs_map[bucket] = buf
            self.observe_graphs[bucket] = g

        self.graph_sizes = _draft_buckets(self.max_batch, (1, 2, 4, 8, 16, 32))
        self._propose_cpu = torch.zeros(
            (3, self.graph_sizes[-1]), dtype=torch.long, pin_memory=True
        )
        self.propose_host = torch.empty(
            (self.graph_sizes[-1], self.width), dtype=torch.long, pin_memory=True
        )
        for bucket in sorted(self.graph_sizes, reverse=True):
            buf = torch.zeros((3, bucket), device=device, dtype=torch.long)
            self._propose_all_width(*buf.unbind())
            torch.cuda.synchronize(device)
            g = torch.cuda.CUDAGraph()
            ctx = torch.cuda.graph(g, pool=pool) if pool is not None else torch.cuda.graph(g)
            with ctx:
                out = self._propose_all_width(*buf.unbind())
            self.graph_inputs[bucket] = buf
            self.graph_outputs[bucket] = out
            self.graphs[bucket] = g

            lbuf = torch.zeros((3, bucket), device=device, dtype=torch.long)
            self._forward_logits(*lbuf.unbind())
            torch.cuda.synchronize(device)
            lg = torch.cuda.CUDAGraph()
            lctx = torch.cuda.graph(lg, pool=pool) if pool is not None else torch.cuda.graph(lg)
            with lctx:
                lout = self._forward_logits(*lbuf.unbind())
            self.logits_graph_inputs[bucket] = lbuf
            self.logits_graph_outputs[bucket] = lout
            self.logits_graphs[bucket] = lg

    def release_graphs(self) -> None:
        for g in (
            list(self.graphs.values())
            + list(self.logits_graphs.values())
            + list(self.observe_graphs.values())
        ):
            g.reset()
        self.graphs.clear()
        self.graph_inputs.clear()
        self.graph_outputs.clear()
        self.logits_graphs.clear()
        self.logits_graph_inputs.clear()
        self.logits_graph_outputs.clear()
        self.observe_graphs.clear()
        self.observe_inputs_map.clear()
        self.graph_sizes = ()
        self.observe_sizes = ()

    @torch.inference_mode()
    def propose(
        self,
        owners: list[int] | torch.Tensor,
        anchors: list[int] | torch.Tensor,
        positions: list[int] | torch.Tensor,
        *,
        num_candidates: int | None = None,
    ) -> torch.Tensor:
        k = self.candidates if num_candidates is None else min(num_candidates, self.width)
        n = len(owners)
        at = bisect_left(self.graph_sizes, n) if self.graph_sizes else -1
        if isinstance(owners, torch.Tensor):
            if 0 <= at < len(self.graph_sizes):
                bucket = self.graph_sizes[at]
                buf = self.graph_inputs[bucket]
                if n < bucket:
                    buf.zero_()
                for dest, src in zip(buf.unbind(), (owners, anchors, positions)):
                    dest[:n].copy_(src)
                self.graphs[bucket].replay()
                return self.graph_outputs[bucket][:n, :k]
            return self._propose_all_width(owners, anchors, positions)[:, :k]

        if 0 <= at < len(self.graph_sizes):
            bucket = self.graph_sizes[at]
            assert self._propose_cpu is not None
            cpu = self._propose_cpu
            cpu[0, :n] = torch.tensor(owners, dtype=torch.long)
            cpu[1, :n] = torch.tensor(anchors, dtype=torch.long)
            cpu[2, :n] = torch.tensor(positions, dtype=torch.long)
            if n < bucket:
                cpu[:, n:bucket].zero_()
            self.graph_inputs[bucket].copy_(cpu[:, :bucket], non_blocking=True)
            self.graphs[bucket].replay()
            return self.graph_outputs[bucket][:n, :k]

        return self._propose_all_width(
            torch.tensor(owners, device=self.device, dtype=torch.long),
            torch.tensor(anchors, device=self.device, dtype=torch.long),
            torch.tensor(positions, device=self.device, dtype=torch.long),
        )[:, :k]

    def _run_logits(
        self, owners: list[int], anchors: list[int], positions: list[int]
    ) -> torch.Tensor:
        n = len(owners)
        at = bisect_left(self.graph_sizes, n) if self.graph_sizes else -1
        if 0 <= at < len(self.graph_sizes):
            bucket = self.graph_sizes[at]
            assert self._propose_cpu is not None
            cpu = self._propose_cpu
            cpu[0, :n] = torch.tensor(owners, dtype=torch.long)
            cpu[1, :n] = torch.tensor(anchors, dtype=torch.long)
            cpu[2, :n] = torch.tensor(positions, dtype=torch.long)
            if n < bucket:
                cpu[:, n:bucket].zero_()
            self.logits_graph_inputs[bucket].copy_(cpu[:, :bucket], non_blocking=True)
            self.logits_graphs[bucket].replay()
            return self.logits_graph_outputs[bucket][:n]
        return self._forward_logits(
            torch.tensor(owners, device=self.device, dtype=torch.long),
            torch.tensor(anchors, device=self.device, dtype=torch.long),
            torch.tensor(positions, device=self.device, dtype=torch.long),
        )

    @torch.inference_mode()
    def propose_stochastic(
        self,
        owners: list[int],
        anchors: list[int],
        positions: list[int],
        params_list: list[SamplingParams],
        generators: list[torch.Generator | None],
        *,
        num_candidates: int | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Propose K candidates and return `(tokens [n, K], draft_probs {row: [K, V]})`."""
        k = self.candidates if num_candidates is None else min(num_candidates, self.width)
        tp = get_tp_group()
        device = self.device
        n = len(owners)
        local_logits = self._run_logits(owners, anchors, positions)
        last = self.blocks[-1]
        assert last.markov_w1 is not None and last.markov_w2 is not None
        # Zero-sync anchor read: reuse already-staged GPU buffer from _run_logits when captured.
        at = bisect_left(self.graph_sizes, n) if self.graph_sizes else -1
        if 0 <= at < len(self.graph_sizes):
            token = self.logits_graph_inputs[self.graph_sizes[at]][1, :n].clone()
        else:
            token = torch.tensor(anchors, dtype=torch.long, pin_memory=True).to(
                device, non_blocking=True
            )
        proposed: list[torch.Tensor] = []
        active_stoch = [i for i, s in enumerate(params_list) if not s.is_greedy]
        probs_per_row: dict[int, list[torch.Tensor]] = {i: [] for i in active_stoch}
        all_stoch = len(active_stoch) == n
        same_p = False
        p0 = params_list[active_stoch[0]] if active_stoch else None
        s_idx: torch.Tensor | None = None
        if active_stoch:
            same_p = all(
                (params_list[i].temperature, params_list[i].top_k, params_list[i].top_p, params_list[i].min_p)
                == (p0.temperature, p0.top_k, p0.top_p, p0.min_p)
                and generators[i] is None
                for i in active_stoch
            )
            if same_p and not all_stoch and tp.rank_in_group == 0:
                s_idx = torch.tensor(active_stoch, dtype=torch.long, pin_memory=True).to(
                    device, non_blocking=True
                )
        from ..sample.sampler import _fi_sampling

        for j in range(k):
            embed = F.embedding(token, last.markov_w1)
            bias = torch.mm(embed, last.markov_w2.T, out_dtype=torch.float32)
            shard_logits = local_logits[:, j] + bias
            if not active_stoch:
                token = self.target_model.lm_head.greedy_from_shard(shard_logits)
            else:
                if tp.world_size > 1:
                    shards = torch.empty(
                        (tp.world_size, *shard_logits.shape),
                        dtype=torch.float32,
                        device=device,
                    )
                    dist.all_gather_single(
                        shards.flatten(0, 1),
                        shard_logits.contiguous(),
                        group=tp.device_group,
                    )
                    full_logits = shards.transpose(0, 1).reshape(n, -1)
                else:
                    full_logits = shard_logits
                if tp.rank_in_group == 0:
                    if same_p and all_stoch:
                        q_batch = prepare_probs(full_logits, p0)
                        if _fi_sampling is not None:
                            token = _fi_sampling.sampling_from_probs(q_batch).to(torch.long)
                        else:
                            token = torch.multinomial(q_batch, 1).squeeze(-1)
                        for orig_i in range(n):
                            probs_per_row[orig_i].append(q_batch[orig_i])
                    elif same_p and s_idx is not None:
                        next_tok = full_logits.argmax(dim=-1)
                        q_batch = prepare_probs(full_logits.index_select(0, s_idx), p0)
                        if _fi_sampling is not None:
                            picked_batch = _fi_sampling.sampling_from_probs(q_batch).to(torch.long)
                        else:
                            picked_batch = torch.multinomial(q_batch, 1).squeeze(-1)
                        next_tok.index_copy_(0, s_idx, picked_batch)
                        for local_i, orig_i in enumerate(active_stoch):
                            probs_per_row[orig_i].append(q_batch[local_i])
                        token = next_tok
                    else:
                        next_tok = full_logits.argmax(dim=-1)
                        for orig_i in active_stoch:
                            row_p = prepare_probs(
                                full_logits[orig_i : orig_i + 1], params_list[orig_i]
                            )[0]
                            probs_per_row[orig_i].append(row_p)
                            gen = generators[orig_i]
                            picked = torch.multinomial(
                                row_p.unsqueeze(0), 1, generator=gen
                            ).squeeze()
                            next_tok[orig_i] = picked
                        token = next_tok
                else:
                    token = torch.empty(n, dtype=torch.long, device=device)
                if tp.world_size > 1:
                    dist.broadcast(token, src=tp.ranks[0], group=tp.device_group)
            proposed.append(token)

        out_tokens = torch.stack(proposed, dim=1)
        draft_probs: dict[int, torch.Tensor] = {}
        if tp.rank_in_group == 0:
            for orig_i, plist in probs_per_row.items():
                draft_probs[orig_i] = torch.stack(plist, dim=0)
        return out_tokens, draft_probs
