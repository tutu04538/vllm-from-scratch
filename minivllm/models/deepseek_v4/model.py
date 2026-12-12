"""DeepSeek V4 causal LM, with TP4 projections and eight expert owners."""

import json
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from .layout import DEFAULT_PREFILL_TOKEN_BUDGET, CacheLayout


class DeepseekV4ForCausalLM:
    def __init__(self, model, parallel, device, max_len, num_blocks, max_requests):
        from .block import DeepSeekV4Block

        parallel = replace(
            parallel, fp32_reduce=parallel.tp_reduce_dtype == "fp32"
        )
        path = Path(model)
        self.config = json.loads((path / "config.json").read_text())
        index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.parallel, self.device, self.max_len = parallel, device, max_len
        if (
            parallel.tp != 4
            or parallel.world != 8
            or self.config["num_hidden_layers"] != 43
        ):
            raise ValueError("this runtime requires 43 layers and TP4 x DP2 / EP8")
        self.blocks = []
        self.caches = []
        for i in range(self.config["num_hidden_layers"]):
            block = DeepSeekV4Block(path, i, max_len, device, parallel)
            self.blocks.append(block)
            if block.attn.r:
                block.attn.prepare_pool_weight(
                    "attn.compressor", release_originals=True
                )
                if block.attn.r == 4:
                    block.attn.prepare_pool_weight(
                        "attn.indexer.compressor", release_originals=True
                    )

        def weight(name, shard=False):
            with safe_open(path / index[name], framework="pt") as f:
                data = f.get_slice(name)
                if shard:
                    size, rem = divmod(data.get_shape()[0], parallel.tp)
                    if rem:
                        raise ValueError(
                            "vocabulary must divide evenly across TP ranks"
                        )
                    out = data[parallel.shard * size : (parallel.shard + 1) * size]
                else:
                    out = f.get_tensor(name)
                return out.to(device)

        self.embed = weight("embed.weight", True)
        self.head = weight("head.weight", True)
        self.norm = weight("norm.weight")
        self.hc = [
            weight(name) for name in ("hc_head_fn", "hc_head_scale", "hc_head_base")
        ]
        loaded = {
            "embed.weight",
            "head.weight",
            "norm.weight",
            "hc_head_fn",
            "hc_head_scale",
            "hc_head_base",
        }
        for block in self.blocks:
            loaded.update(block.w.manifest)

        def remote_expert(key):
            if ".ffn.experts." not in key:
                return False
            eid = int(key.split(".ffn.experts.")[1].split(".")[0])
            return eid not in self.blocks[0].w.local_experts

        ignored = {k for k in index if k.startswith("mtp.")}
        remote = {k for k in index if k.startswith("layers.") and remote_expert(k)}
        self.audit = {
            "loaded": sorted(loaded),
            "draft": sorted(ignored),
            "other_ranks": sorted(remote),
            "missing": sorted(loaded - set(index)),
            "unexpected": sorted(set(index) - loaded - ignored - remote),
        }
        if self.audit["missing"] or self.audit["unexpected"]:
            raise ValueError("checkpoint coverage mismatch")

        torch.cuda.empty_cache()
        self.draft = None
        self.max_requests = max_requests
        if num_blocks:
            self.allocate_cache(num_blocks)

    def enable_dspark(self, path, candidates=3, max_batch=1, verifier="serial"):
        from .dspark import DSpark

        before = torch.cuda.memory_allocated(self.device)
        self.draft = DSpark(self, path, candidates, max_batch, verifier)
        torch.cuda.empty_cache()
        self.draft.resident_bytes = torch.cuda.memory_allocated(self.device) - before
        local = {key for block in self.draft.blocks for key in block.w.manifest}
        owned = self.blocks[0].w.local_experts
        remote = {
            key
            for key in self.audit["draft"]
            if ".ffn.experts." in key
            and int(key.split(".ffn.experts.", 1)[1].split(".", 1)[0]) not in owned
        }
        if local | remote != set(self.audit["draft"]):
            raise ValueError("DSpark checkpoint coverage mismatch")
        self.audit["loaded"] = sorted(set(self.audit["loaded"]) | local)
        self.audit["other_ranks"] = sorted(set(self.audit["other_ranks"]) | remote)
        self.audit["draft"] = []

    def allocate_cache(self, blocks, *, max_batch_tokens=DEFAULT_PREFILL_TOKEN_BUDGET):
        from .paged import LayerCache

        self.layout = CacheLayout(
            blocks, self.max_requests, self.max_len, max_batch_tokens
        )
        self.caches = [
            LayerCache(self.layout, block.attn.r, self.device) for block in self.blocks
        ]

    def cache_bytes(self):
        return self.layout.sizes([b.attn.r for b in self.blocks])

    def fixed_experts(self, block, x, weights, ids, *, group_gathers=False):
        # Each TP rank contributes one disjoint interval. Bucket padding makes
        # sizes constant on both replicas, including when one replica is idle.
        p = self.parallel
        chunk = len(x) if p.sequence_parallel else (len(x) + p.tp - 1) // p.tp

        def send(t):
            if p.sequence_parallel:
                local = t.contiguous()
            else:
                padded = t.new_zeros((chunk * p.tp, *t.shape[1:]))
                padded[: len(t)].copy_(t)
                local = padded.narrow(0, p.shard * chunk, chunk)
            gathered = t.new_empty((chunk * p.world, *t.shape[1:]))
            dist.all_gather_single(gathered, local)
            return gathered

        from .kernels.experts import run

        if group_gathers and p.sequence_parallel:
            # Coalesced c10d collectives require a common dtype. The byte views
            # preserve each tensor's representation and do not pack or cast it.
            inputs = [value.contiguous() for value in (x, weights, ids)]
            gathered = [
                value.new_empty((p.world * chunk, *value.shape[1:])) for value in inputs
            ]
            with dist._coalescing_manager():
                for output, local in zip(gathered, inputs):
                    dist.all_gather_single(output.view(torch.uint8), local.view(torch.uint8))
            all_x, all_weights, all_ids = gathered
        else:
            all_x, all_weights, all_ids = send(x), send(weights), send(ids)

        total = run(
            all_x,
            block.packed,
            all_weights,
            all_ids,
            block.c["n_routed_experts"],
            block.ownership,
            block.workspace,
            block.c["swiglu_limit"],
            block.w.local_experts.start,
        )
        # FP32 accumulation avoids replica-specific BF16 rounding from the
        # different NCCL reduction orders for equally routed tokens.
        partial = total.float() if p.ep_reduce_dtype == "fp32" else total
        reduced = partial.new_empty((chunk, x.size(1)))
        dist.reduce_scatter_single(reduced, partial)
        own = reduced.to(x.dtype)
        return own if p.sequence_parallel else p.gather_tokens(own, len(x))

    @torch.inference_mode()
    def forward(self, batch, layer_trace=None, *, collect_draft=True):
        from .kernels.rms_norm import rms_norm
        from .kernels import mhc_triton
        from .paged import paged_attention

        p = self.parallel
        local_ids = batch.ids.long() - p.shard * self.embed.shape[0]
        own = (local_ids >= 0) & (local_ids < self.embed.size(0))
        first = F.embedding(local_ids.clamp(0, self.embed.size(0) - 1), self.embed)
        first = first * own[:, None]
        rows = len(batch.ids)
        not_sp_padding = None
        if p.sequence_parallel:
            first = p.reduce_scatter_tokens(first)
            ids = p.shard_tokens(batch.ids)
            if rows % p.tp:
                row_offset = p.shard * len(ids)
                not_sp_padding = (
                    torch.arange(len(ids), device=ids.device) + row_offset
                ) < rows
        else:
            first = p.sum_tp(first)
            ids = batch.ids
        residual = first[:, None, :].expand(-1, self.config["hc_mult"], -1).contiguous()
        ffn = None
        for b, cache in zip(self.blocks, self.caches):
            if ffn is None:
                post, mix, x = b.pre(residual, "attn")
            else:
                residual, post, mix, x = b.bridge(ffn, residual, post, mix, "attn")
            att_in = p.gather_tokens(x, rows) if p.sequence_parallel else x
            att = paged_attention(
                b.attn, att_in, batch, cache, partial_output=p.sequence_parallel
            )
            if p.sequence_parallel:
                att = p.reduce_scatter_tokens(att)
            residual, post, mix, x = b.bridge(att, residual, post, mix, "ffn")
            weights, selected = b.route(x, ids)
            if not_sp_padding is not None:
                weights = weights.masked_fill(~not_sp_padding[:, None], 0)
                selected = selected.masked_fill(~not_sp_padding[:, None], 0)
                x = x.masked_fill(~not_sp_padding[:, None], 0)
            side = batch.shared_expert_stream
            if side is not None:
                main = torch.cuda.current_stream(x.device)
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    shared = b.shared_partial(x)
            routed = self.fixed_experts(b, x, weights, selected, group_gathers=batch.group_ep_all_gather)
            if side is None:
                shared = b.shared_partial(x)
            else:
                main.wait_stream(side)
                shared.record_stream(main)
            if not p.sequence_parallel:
                shared = p.sum_tp(shared)
            ffn = routed + shared
            if collect_draft and self.draft is not None and b.layer in self.draft.layers:
                state = mhc_triton.post(ffn, residual, post, mix).mean(dim=1)
                if p.sequence_parallel:
                    state = p.gather_tokens(state, rows)
                self.draft.features[:rows, self.draft.layers.index(b.layer)].copy_(state)
            if layer_trace is not None:
                value = mhc_triton.post(ffn, residual, post, mix)
                if p.sequence_parallel:
                    value = p.gather_tokens(value, rows)
                layer_trace.append(value[-1].clone())
        hidden = mhc_triton.post(ffn, residual, post, mix)
        out = first.new_empty(first.shape)
        eps = self.config["rms_norm_eps"]
        mhc_triton.head(
            hidden,
            *self.hc,
            out,
            out.size(1),
            eps,
            self.config["hc_eps"],
            self.config["hc_mult"],
        )
        normalized = rms_norm(out, self.norm, eps)
        return p.gather_tokens(normalized, rows) if p.sequence_parallel else normalized

    def logits(self, hidden):
        partial = F.linear(hidden, self.head)
        shards = torch.empty(
            (self.parallel.tp, *partial.shape), dtype=partial.dtype, device=self.device
        )
        dist.all_gather_single(shards.flatten(0, 1), partial, group=self.parallel.group)
        return shards.transpose(0, 1).reshape(len(hidden), -1).float()

    def greedy(self, hidden):
        return self.greedy_from_shard(F.linear(hidden, self.head))

    def greedy_from_shard(self, local_logits):
        scores, local_ids = local_logits.max(dim=1)
        scores_and_ids = torch.stack((scores.float(), local_ids.float()))
        gathered = scores_and_ids.new_empty((self.parallel.tp, *scores_and_ids.shape))
        dist.all_gather_single(
            gathered.flatten(0, 1), scores_and_ids, group=self.parallel.group
        )
        # Contiguous vocabulary shards are ordered by token ID. Argmax picks
        # the lowest shard on ties, and Tensor.max picks its lowest local ID.
        shard = gathered[:, 0].argmax(dim=0)
        local_ids = gathered[:, 1].gather(0, shard[None]).flatten().long()
        return shard * self.head.shape[0] + local_ids
