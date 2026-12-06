"""DeepSeek V4 causal LM, with TP4 projections and eight expert owners."""

import json
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open


class DeepseekV4ForCausalLM:
    def __init__(self, model, parallel, device, max_len, num_blocks, max_requests):
        from .block import DeepSeekV4Block

        parallel = replace(parallel, fp32_reduce=True)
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

        self.max_requests = max_requests
        if num_blocks:
            self.allocate_cache(num_blocks)

    def allocate_cache(self, blocks):
        from .layout import CacheLayout
        from .paged import LayerCache

        self.layout = CacheLayout(blocks, self.max_requests, self.max_len)
        self.caches = [
            LayerCache(self.layout, block.attn.r, self.device) for block in self.blocks
        ]

    def cache_bytes(self):
        return self.layout.sizes([b.attn.r for b in self.blocks])

    def fixed_experts(self, block, x, weights, ids):
        # Each TP rank contributes one disjoint interval. Bucket padding makes
        # sizes constant on both replicas, including when one replica is idle.
        p = self.parallel
        chunk = (len(x) + p.tp - 1) // p.tp

        def send(t):
            padded = t.new_zeros((chunk * p.tp, *t.shape[1:]))
            padded[: len(t)].copy_(t)
            local = padded.narrow(0, p.shard * chunk, chunk)
            gathered = t.new_empty((chunk * p.world, *t.shape[1:]))
            dist.all_gather_single(gathered, local)
            return gathered

        from .kernels.experts import run

        total = run(
            send(x),
            block.packed,
            send(weights),
            send(ids),
            block.c["n_routed_experts"],
            block.ownership,
            block.workspace,
            block.c["swiglu_limit"],
            block.w.local_experts.start,
        )
        # FP32 accumulation avoids replica-specific BF16 rounding from the
        # different NCCL reduction orders for equally routed tokens.
        reduced = torch.empty((chunk, x.size(1)), dtype=torch.float32, device=x.device)
        dist.reduce_scatter_single(reduced, total.float())
        own = reduced.to(x.dtype)
        received = x.new_empty((p.tp * chunk, x.size(1)))
        dist.all_gather_single(received, own, group=p.group)
        return received[: len(x)]

    @torch.inference_mode()
    def forward(self, batch, layer_trace=None):
        from ...layers.ops.layernorm import rms_norm
        from .kernels.mhc import mhc_post_tilelang
        from .kernels.mhc_tiles import hc_head_fuse_tilelang
        from .paged import paged_attention

        p = self.parallel
        local_ids = batch.ids.long() - p.shard * self.embed.shape[0]
        own = (local_ids >= 0) & (local_ids < self.embed.size(0))
        first = p.sum_tp(
            F.embedding(local_ids.clamp(0, self.embed.size(0) - 1), self.embed)
            * own[:, None]
        )
        residual = first[:, None, :].expand(-1, self.config["hc_mult"], -1).contiguous()
        ffn = None
        for b, cache in zip(self.blocks, self.caches):
            if ffn is None:
                post, mix, x = b.pre(residual, "attn")
            else:
                residual, post, mix, x = b.bridge(ffn, residual, post, mix, "attn")
            att = paged_attention(b.attn, x, batch, cache)
            residual, post, mix, x = b.bridge(att, residual, post, mix, "ffn")
            weights, selected = b.route(x, batch.ids)
            ffn = self.fixed_experts(b, x, weights, selected) + p.sum_tp(
                b.shared_partial(x)
            )
            if layer_trace is not None:
                layer_trace.append(
                    mhc_post_tilelang(ffn, residual, post, mix)[-1].clone()
                )
        hidden = mhc_post_tilelang(ffn, residual, post, mix)
        out = first.new_empty(first.shape)
        eps = self.config["rms_norm_eps"]
        hc_head_fuse_tilelang(
            hidden,
            *self.hc,
            out,
            out.size(1),
            eps,
            self.config["hc_eps"],
            self.config["hc_mult"],
        )
        return rms_norm(out, self.norm, eps)

    def logits(self, hidden):
        partial = F.linear(hidden, self.head)
        shards = torch.empty(
            (self.parallel.tp, *partial.shape), dtype=partial.dtype, device=self.device
        )
        dist.all_gather_single(shards.flatten(0, 1), partial, group=self.parallel.group)
        return shards.transpose(0, 1).reshape(len(hidden), -1).float()

    def greedy(self, hidden):
        scores, local_ids = F.linear(hidden, self.head).max(dim=1)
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
