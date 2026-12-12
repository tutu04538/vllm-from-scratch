"""DeepSeek-V4-0731's three checkpoint-backed DSpark stages, TP4/EP8."""
from bisect import bisect_left

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .block import DeepSeekV4Block
from .kernels import mhc_triton as mhc_backend
from .kernels.rms_norm import rms_norm
from .sampler import SamplingSpec, prepare_probs


def rotate(x, trig):
    pairs = x[..., -64:].float().unflatten(-1, (32, 2))
    cosine, sine = trig.float().chunk(2, -1)
    while cosine.ndim < pairs.ndim - 1:
        cosine, sine = cosine.unsqueeze(-2), sine.unsqueeze(-2)
    a, b = pairs.unbind(-1)
    rotated = torch.stack((a * cosine - b * sine, a * sine + b * cosine), -1)
    return torch.cat((x[..., :-64], rotated.flatten(-2).to(x.dtype)), -1)


def draft_kv(block, x, positions):
    w = block.w
    v = rms_norm(
        w.projection("attn.wkv", x),
        w["attn.kv_norm.weight"],
        w.config["rms_norm_eps"],
    )
    v = rotate(v, block.attn.trig[positions])
    # The official draft uses 64-element UE8M0 groups and an unquantized RoPE tail.
    groups = v[:, :-64].reshape(-1, 7, 64).float()
    scale = torch.exp2(
        torch.ceil(torch.log2(groups.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448))
    )
    body = ((groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).to(
        v.dtype
    )
    return torch.cat((body.flatten(1), v[:, -64:]), -1)


def _draft_buckets(limit, candidates):
    base = [s for s in candidates if s <= limit]
    if limit not in base:
        base.append(limit)
    return tuple(sorted(set(base)))


class DSpark:
    def __init__(self, model, path, candidates, max_batch, verifier):
        self.model = model
        c = model.config
        self.width = c["dspark_block_size"]
        if not 1 <= candidates <= self.width or not 1 <= max_batch <= model.max_requests:
            raise ValueError("invalid DSpark candidate count or replica batch limit")
        self.candidates, self.max_batch = candidates, max_batch
        self.layers = tuple(c["dspark_target_layer_ids"])
        if verifier not in ("serial", "block"):
            raise ValueError("expected serial or block verification")
        self.verifier = verifier
        self.graph = None
        self.graphs = {}
        self.graph_inputs = {}
        self.graph_outputs = {}
        self.logits_graphs = {}
        self.logits_graph_inputs = {}
        self.logits_graph_outputs = {}
        self.graph_sizes = ()
        self.observe_graph = None
        self.observe_graphs = {}
        self.observe_inputs_map = {}
        self.observe_padding_map = {}
        self.observe_sizes = ()
        self.shared_expert_stream = None
        self._propose_cpu = None
        self.propose_host = None
        self._observe_cpu = None
        self._observe_pad_slots = None
        self.window = c["sliding_window"]
        self.blocks = [
            DeepSeekV4Block(
                path,
                i,
                model.max_len + self.width + 1,
                model.device,
                model.parallel,
                draft=True,
            )
            for i in range(c["num_hidden_layers"], len(c["compress_ratios"]))
        ]
        for b in self.blocks:
            # Uncompressed draft attention uses the unscaled RoPE frequencies.
            freq = 1 / (
                c["rope_theta"]
                ** (torch.arange(0, 64, 2, device=model.device).float() / 64)
            )
            phase = torch.outer(
                torch.arange(
                    model.max_len + self.width + 1, device=model.device
                ).float(),
                freq,
            )
            b.attn.trig = torch.cat((phase.cos(), phase.sin()), -1)
            raw = b.w.tensors.pop("attn.wo_a.weight")
            sf = b.w.tensors.pop("attn.wo_a.scale").view(torch.float8_e8m0fnu).float()
            b.draft_wo = (
                raw.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float()
                * sf[:, None, :, None]
            ).to(torch.bfloat16).reshape(b.attn.groups, c["o_lora_rank"], -1)
            del b.attn.wo
        self.cache = torch.zeros(
            (len(self.blocks), model.max_requests + 1, self.window, c["head_dim"]),
            dtype=torch.bfloat16,
            device=model.device,
        )
        self.features = None

    def bind(self, max_tokens):
        self.features = torch.empty(
            (max_tokens, len(self.layers), self.model.config["hidden_size"]),
            dtype=torch.bfloat16,
            device=self.model.device,
        )

    def observe(self, indices, owners, positions):
        """Only committed target rows enter the draft's sliding window."""
        if not indices:
            return
        window = self.window
        n_in = len(indices)
        # Fast path: decode/verify rounds have <= window rows and distinct slots per request.
        if n_in <= window and self.observe_sizes:
            seen = set()
            unique = True
            idx_list = []
            pos_list = []
            slot_list = []
            for i, owner, pos in zip(indices, owners, positions):
                slot = owner * window + (pos % window)
                if slot in seen:
                    unique = False
                    break
                seen.add(slot)
                idx_list.append(i)
                pos_list.append(pos)
                slot_list.append(slot)
            if not unique:
                writes = {}
                for i, owner, pos in zip(indices, owners, positions):
                    writes[owner * window + pos % window] = (i, pos)
                slot_list = list(writes)
                idx_list = [v[0] for v in writes.values()]
                pos_list = [v[1] for v in writes.values()]
        else:
            # A long prefill can wrap the ring repeatedly. Write each slot only once.
            writes = {}
            for i, owner, pos in zip(indices, owners, positions):
                writes[owner * window + pos % window] = (i, pos)
            slot_list = list(writes)
            idx_list = [v[0] for v in writes.values()]
            pos_list = [v[1] for v in writes.values()]

        n = len(slot_list)
        at = bisect_left(self.observe_sizes, n) if self.observe_sizes else -1
        if 0 <= at < len(self.observe_sizes):
            bucket = self.observe_sizes[at]
            cpu = self._observe_cpu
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
            device = self.model.device
            idx = torch.tensor(idx_list, device=device, dtype=torch.long)
            pos = torch.tensor(pos_list, device=device, dtype=torch.long)
            slots = torch.tensor(slot_list, device=device, dtype=torch.long)
            self._store(idx, pos, slots)

    def _store(self, idx, pos, slots):
        features = self.features.index_select(0, idx).flatten(1)
        w = self.blocks[0].w
        main = rms_norm(
            w.projection("main_proj", features),
            w["main_norm.weight"],
            w.config["rms_norm_eps"],
        )
        for b, kv in zip(self.blocks, self.cache):
            kv.flatten(0, 1).index_copy_(0, slots, draft_kv(b, main, pos))

    def capture_one(self, pool=None, shared_expert_stream=None):
        """Capture CUDA graphs for draft observation and batched proposals."""
        self.shared_expert_stream = shared_expert_stream
        device = self.model.device
        max_obs = min(self.window, (self.candidates + 1) * self.max_batch)
        self.observe_sizes = _draft_buckets(
            max_obs, (self.candidates + 1, 8, 16, 32, 64)
        )
        self._observe_cpu = torch.zeros(
            (3, self.observe_sizes[-1]), dtype=torch.long, pin_memory=True
        )
        self._observe_pad_slots = torch.arange(self.observe_sizes[-1], dtype=torch.long)
        for bucket in sorted(self.observe_sizes, reverse=True):
            pad = torch.zeros((3, bucket), device=device, dtype=torch.long)
            pad[2] = torch.arange(bucket, device=device, dtype=torch.long)
            buf = pad.clone()
            self._store(*buf.unbind())
            torch.cuda.synchronize(device)
            g = torch.cuda.CUDAGraph()
            ctx = (
                torch.cuda.graph(g, pool=pool)
                if pool is not None
                else torch.cuda.graph(g)
            )
            with ctx:
                self._store(*buf.unbind())
            self.observe_padding_map[bucket] = pad
            self.observe_inputs_map[bucket] = buf
            self.observe_graphs[bucket] = g
        self.observe_graph = self.observe_graphs[self.observe_sizes[0]]

        self.graph_sizes = _draft_buckets(self.max_batch, (1, 2, 4, 8, 16))
        self._propose_cpu = torch.zeros(
            (3, self.graph_sizes[-1]), dtype=torch.long, pin_memory=True
        )
        self.propose_host = torch.empty(
            (self.graph_sizes[-1], self.candidates), dtype=torch.long, pin_memory=True
        )
        for bucket in sorted(self.graph_sizes, reverse=True):
            buf = torch.zeros((3, bucket), device=device, dtype=torch.long)
            self._propose(*buf.unbind())
            torch.cuda.synchronize(device)
            g = torch.cuda.CUDAGraph()
            ctx = (
                torch.cuda.graph(g, pool=pool)
                if pool is not None
                else torch.cuda.graph(g)
            )
            with ctx:
                out = self._propose(*buf.unbind())
            self.graph_inputs[bucket] = buf
            self.graph_outputs[bucket] = out
            self.graphs[bucket] = g

            # Capture 3-stage draft logits graph for stochastic rejection sampling.
            lbuf = torch.zeros((3, bucket), device=device, dtype=torch.long)
            self._forward_logits(*lbuf.unbind())
            torch.cuda.synchronize(device)
            lg = torch.cuda.CUDAGraph()
            lctx = (
                torch.cuda.graph(lg, pool=pool)
                if pool is not None
                else torch.cuda.graph(lg)
            )
            with lctx:
                lout = self._forward_logits(*lbuf.unbind())
            self.logits_graph_inputs[bucket] = lbuf
            self.logits_graph_outputs[bucket] = lout
            self.logits_graphs[bucket] = lg
        self.graph = self.graphs[1]

    def release_graphs(self):
        for g in (
            list(self.graphs.values())
            + list(self.logits_graphs.values())
            + list(self.observe_graphs.values())
        ):
            if g is not None:
                g.reset()
        self.graphs.clear()
        self.graph_inputs.clear()
        self.graph_outputs.clear()
        self.logits_graphs.clear()
        self.logits_graph_inputs.clear()
        self.logits_graph_outputs.clear()
        self.observe_graphs.clear()
        self.observe_inputs_map.clear()
        self.observe_padding_map.clear()
        self.graph_sizes = ()
        self.observe_sizes = ()
        self.graph = self.observe_graph = None

    def propose(self, owners, anchors, positions):
        if isinstance(owners, torch.Tensor):
            n = len(owners)
            at = bisect_left(self.graph_sizes, n) if self.graph_sizes else -1
            if not (0 <= at < len(self.graph_sizes)):
                return self._propose(owners, anchors, positions)
            bucket = self.graph_sizes[at]
            buf = self.graph_inputs[bucket]
            if n < bucket:
                buf.zero_()
            for dest, source in zip(buf.unbind(), (owners, anchors, positions)):
                dest[:n].copy_(source)
            self.graphs[bucket].replay()
            return self.graph_outputs[bucket][:n]
        n = len(owners)
        at = bisect_left(self.graph_sizes, n) if self.graph_sizes else -1
        if 0 <= at < len(self.graph_sizes):
            bucket = self.graph_sizes[at]
            cpu = self._propose_cpu
            cpu[0, :n] = torch.tensor(owners, dtype=torch.long)
            cpu[1, :n] = torch.tensor(anchors, dtype=torch.long)
            cpu[2, :n] = torch.tensor(positions, dtype=torch.long)
            if n < bucket:
                cpu[:, n:bucket].zero_()
            self.graph_inputs[bucket].copy_(cpu[:, :bucket], non_blocking=True)
            self.graphs[bucket].replay()
            return self.graph_outputs[bucket][:n]
        device = self.model.device
        return self._propose(
            torch.tensor(owners, device=device, dtype=torch.long),
            torch.tensor(anchors, device=device, dtype=torch.long),
            torch.tensor(positions, device=device, dtype=torch.long),
        )

    def _run_logits(self, owners, anchors, positions):
        n = len(owners)
        at = bisect_left(self.graph_sizes, n) if self.graph_sizes else -1
        if 0 <= at < len(self.graph_sizes):
            bucket = self.graph_sizes[at]
            cpu = self._propose_cpu
            cpu[0, :n] = torch.tensor(owners, dtype=torch.long)
            cpu[1, :n] = torch.tensor(anchors, dtype=torch.long)
            cpu[2, :n] = torch.tensor(positions, dtype=torch.long)
            if n < bucket:
                cpu[:, n:bucket].zero_()
            self.logits_graph_inputs[bucket].copy_(cpu[:, :bucket], non_blocking=True)
            self.logits_graphs[bucket].replay()
            return self.logits_graph_outputs[bucket][:n]
        device = self.model.device
        return self._forward_logits(
            torch.tensor(owners, device=device, dtype=torch.long),
            torch.tensor(anchors, device=device, dtype=torch.long),
            torch.tensor(positions, device=device, dtype=torch.long),
        )

    def propose_stochastic(self, owners, anchors, positions, specs, generators):
        """Propose K candidates and return (tokens [n, K], draft_probs {row: [K, V]}).

        Rows with greedy SamplingSpec use argmax; rows with temperature >= 1e-5
        sample from the filtered draft distribution and return q_0..q_{K-1} on
        TP shard 0 for lossless rejection sampling.
        """
        model = self.model
        p = model.parallel
        device = model.device
        n = len(owners)
        local_logits = self._run_logits(owners, anchors, positions)
        w = self.blocks[-1].w
        token = torch.tensor(anchors, device=device, dtype=torch.long)
        proposed = []
        active_stoch = [i for i, s in enumerate(specs) if not s.is_greedy]
        probs_per_row = {i: [] for i in active_stoch}

        for j in range(self.candidates):
            embed = F.embedding(token, w["markov_head.markov_w1.weight"])
            bias = torch.mm(
                embed, w["markov_head.markov_w2.weight"].T, out_dtype=torch.float32
            )
            shard_logits = local_logits[:, j] + bias
            if not active_stoch:
                token = model.greedy_from_shard(shard_logits)
            else:
                # Gather full vocab logits across TP4 for stochastic rows.
                shards = torch.empty(
                    (p.tp, *shard_logits.shape), dtype=torch.float32, device=device
                )
                dist.all_gather_single(
                    shards.flatten(0, 1), shard_logits.contiguous(), group=p.group
                )
                full_logits = shards.transpose(0, 1).reshape(n, -1)
                if p.shard == 0:
                    next_tok = full_logits.argmax(dim=-1)
                    s_idx = torch.tensor(active_stoch, device=device, dtype=torch.long)
                    s_specs = [specs[i] for i in active_stoch]
                    q_probs = prepare_probs(full_logits.index_select(0, s_idx), s_specs)
                    for local_i, orig_i in enumerate(active_stoch):
                        gen = generators[orig_i]
                        next_tok[orig_i] = torch.multinomial(
                            q_probs[local_i], num_samples=1, generator=gen
                        )[0]
                        probs_per_row[orig_i].append(q_probs[local_i])
                    token = next_tok
                else:
                    token = torch.empty(n, device=device, dtype=torch.long)
                dist.broadcast(token, src=p.replica * p.tp, group=p.group)
            proposed.append(token)

        out_probs = (
            {i: torch.stack(rows, dim=0) for i, rows in probs_per_row.items()}
            if p.shard == 0
            else {}
        )
        return torch.stack(proposed, dim=1), out_probs

    def _forward_logits(self, owners, anchors, positions):
        """positions are the absolute positions of the first uncomputed target tokens."""
        model = self.model
        p = model.parallel
        n, width = len(owners), self.width
        device = model.device
        rows = n * width
        ids = torch.full(
            (n, width),
            model.config["dspark_noise_token_id"],
            dtype=torch.long,
            device=device,
        )
        ids[:, 0] = anchors
        offsets = torch.arange(width, device=device)
        pos = (positions[:, None] + offsets).flatten()
        local = ids.flatten() - p.shard * len(model.embed)
        x = F.embedding(local.clamp(0, len(model.embed) - 1), model.embed)
        x *= ((local >= 0) & (local < len(model.embed)))[:, None]
        x = p.reduce_scatter_tokens(x) if p.sequence_parallel else p.sum_tp(x)
        local_ids = p.shard_tokens(ids.flatten()) if p.sequence_parallel else ids.flatten()
        h = x[:, None, :].expand(-1, model.config["hc_mult"], -1).contiguous()
        invalid = torch.arange(self.window, device=device)[None, :] >= positions[:, None]
        side = self.shared_expert_stream if rows <= 128 else None
        group_ep = p.sequence_parallel and rows <= 32
        scale = 512 ** -0.5
        for block, history in zip(self.blocks, self.cache):
            post, mix, x = block.pre(h, "attn")
            full = p.gather_tokens(x, rows) if p.sequence_parallel else x
            w = block.w
            q = rms_norm(
                w.projection("attn.wq_a", full),
                w["attn.q_norm.weight"],
                w.config["rms_norm_eps"],
            )
            q = w.projection("attn.wq_b", q).view(rows, block.attn.heads, 512)
            q = q * torch.rsqrt(
                q.square().mean(-1, keepdim=True) + w.config["rms_norm_eps"]
            )
            q = rotate(q, block.attn.trig[pos]).view(n, width * block.attn.heads, 512)
            kv = torch.cat(
                (history[owners], draft_kv(block, full, pos).view(n, width, 512)), 1
            )
            # BF16 Tensor-Core matmul with FP32 softmax & sink.
            logits = (
                torch.bmm(q, kv.transpose(1, 2))
                .float()
                .view(n, width, block.attn.heads, -1)
                * scale
            )
            logits[..., : self.window].masked_fill_(
                invalid[:, None, None, :], -torch.inf
            )
            sink = w["attn.attn_sink"].view(1, 1, -1, 1).expand(n, width, -1, -1)
            prob = torch.cat((logits, sink), -1).softmax(-1)[..., :-1].to(kv.dtype)
            out = torch.bmm(
                prob.view(n, width * block.attn.heads, -1), kv
            ).view(rows, block.attn.heads, 512)
            trig = block.attn.trig[pos]
            inv = torch.cat((trig[:, :32], -trig[:, 32:]), -1)
            o = rotate(out, inv).reshape(rows, block.attn.groups, -1)
            o = torch.einsum("ngd,grd->ngr", o, block.draft_wo)
            att = w.projection("attn.wo_b", o.flatten(1))
            if not p.sequence_parallel:
                att = p.sum_tp(att)
            else:
                att = p.reduce_scatter_tokens(att)
            h, post, mix, x = block.bridge(att, h, post, mix, "ffn")
            gate, experts = block.route(x, local_ids)
            if side is not None:
                main = torch.cuda.current_stream(device)
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    shared = block.shared_partial(x)
            routed = model.fixed_experts(
                block, x, gate, experts, group_gathers=group_ep
            )
            if side is None:
                shared = block.shared_partial(x)
            else:
                main.wait_stream(side)
                shared.record_stream(main)
            if not p.sequence_parallel:
                shared = p.sum_tp(shared)
            h = mhc_backend.post(routed + shared, h, post, mix)
        w = self.blocks[-1].w
        out = h.new_empty((len(h), h.size(-1)))
        eps = w.config["rms_norm_eps"]
        mhc_backend.head(
            h,
            w["hc_head_fn"],
            w["hc_head_scale"],
            w["hc_head_base"],
            out,
            out.size(1),
            eps,
            w.config["hc_eps"],
            w.config["hc_mult"],
        )
        out = rms_norm(out, w["norm.weight"], eps)
        if p.sequence_parallel:
            out = p.gather_tokens(out, rows)
        return torch.mm(out, model.head.T, out_dtype=torch.float32).view(n, width, -1)

    def _propose(self, owners, anchors, positions):
        local_logits = self._forward_logits(owners, anchors, positions)
        w = self.blocks[-1].w
        token = anchors
        proposed = []
        for j in range(self.candidates):
            embed = F.embedding(token, w["markov_head.markov_w1.weight"])
            bias = torch.mm(
                embed, w["markov_head.markov_w2.weight"].T, out_dtype=torch.float32
            )
            token = self.model.greedy_from_shard(local_logits[:, j] + bias)
            proposed.append(token)
        return torch.stack(proposed, dim=1)
