"""Run directly for TP1, or with torchrun --standalone --nproc_per_node=4.

Only synthetic tensors are used. Full sorting and full-logit construction
are confined to the reference test; the actual fast path is TP sharded.
"""

import os
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from dsv4_vllm.distributed import parallel_state
from dsv4_vllm.kernels.bf16_radix_top_p import sampling_thresholds
from dsv4_vllm.kernels.fused_rejection_sample import _philox_seed, tp_sample_packed
from dsv4_vllm.kernels.fused_rejection_sample import (
    tp_gumbel_onehot_rejection_from_local_logits as reject,
)
from dsv4_vllm.kernels.fused_rejection_sample import (
    tp_gumbel_sample_from_local_logits as sample,
)
from dsv4_vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.core.sched.output import ModelRunnerOutput
from dsv4_vllm.v1.sample.metadata import SamplingMetadata
from dsv4_vllm.v1.sample.rejection_sampler import RejectionSampler
from dsv4_vllm.v1.sample.sampler import Sampler, prepare_probs, sample_from_logits
from dsv4_vllm.v1.worker.gpu.async_utils import AsyncOutput
from dsv4_vllm.v1.worker.gpu.input_batch import InputBuffers


def _reference(x, t, p, min_p):
    scores, idx = x.double().sort(dim=1, descending=True, stable=True)
    mass = ((scores - scores[:, :1]) / t).exp()
    keep = torch.isfinite(scores)
    if p < 1:
        cdf = mass.cumsum(1)
        keep[:, 1:] &= cdf[:, :-1] < p * cdf[:, -1:]
    keep &= mass >= min_p
    return torch.zeros_like(keep).scatter_(1, idx, keep)


def _agree(tp, values):
    gathered = tp.all_gather_single(values.contiguous()).view(tp.world_size, -1)
    assert torch.equal(gathered, gathered[:1].expand_as(gathered))


def _masks(tp, device):
    width = 129280
    assert width % tp.world_size == 0
    gen = torch.Generator().manual_seed(1024)
    x = torch.randn((16, width), generator=gen).bfloat16()
    x[0].fill_(-50)
    x[0, 0], x[0, -1] = 0, -0.0001
    x[1].fill_(-torch.inf)
    x[1, 0], x[1, -1] = -0.0, 0.0
    x[2].fill_(-3)
    x[3].fill_(-torch.inf)
    x[3, -1] = 1
    x[4].fill_(-torch.inf)
    x[4, :: width // 8] = -0.0001
    x[5].fill_(-torch.inf)
    x[5, :: width // 5] = -2
    x[6] = torch.randint(-4, 4, (width,), generator=gen).bfloat16()
    x[7] *= 0.0001
    x = x.to(device)
    local = x.chunk(tp.world_size, 1)[tp.rank_in_group].contiguous()
    col = torch.arange(local.size(1), device=device)
    num = 0
    for t in (0.6, 1.0, 2.0):
        for p, mp in (
            (0.00001, 0.0),
            (0.4, 0.0),
            (0.5, 0.0),
            (0.8, 0.0),
            (0.9, 0.0),
            (0.95, 0.0),
            (0.999, 0.0),
            (0.95, 0.05),
            (1.0, 0.3),
            (1.0, 1.0),
            (1.0, 0.0),
        ):
            cut, last, minimum, _ = sampling_thresholds(local, t, p, mp, tp)
            mask = (
                torch.isfinite(local)
                & (local >= minimum[:, None])
                & ((local > cut[:, None]) | ((local == cut[:, None]) & (col <= last[:, None])))
            )
            expected = _reference(x, t, p, mp).chunk(tp.world_size, 1)[tp.rank_in_group]
            bad = (mask != expected).sum(1)
            if tp.world_size > 1:
                dist.all_reduce(bad, group=tp.device_group)
            assert not bad.any(), (t, p, mp, bad.tolist())
            num += len(x)
    if tp.is_first_rank:
        print(f"PASS: {num} rows x {width} BF16 logits vs stable FP64 sort", flush=True)

    # A single valid token is split from its near-tie or exact tie across ranks.
    inp = local[:2].repeat(16, 1)
    options = dict(
        temperature=0.6,
        top_p=0.4,
        seed=16,
        tp_group=tp,
        shard_start=tp.rank_in_group * local.size(1),
        vocab_size=width,
    )
    actual = sample(inp, **options)
    drafts = torch.zeros((8, 3), dtype=torch.long, device=device)
    drafts[::2] = width - 1
    count, emitted = reject(inp, drafts, **options)
    assert (actual == 0).all()
    assert (count[::2] == 1).all() and (count[1::2] == 4).all()
    assert (emitted[::2, 0] == 0).all() and (emitted[1::2] == 0).all()
    tied = torch.zeros((2, 4), device=device)
    params = SamplingParams(temperature=0.6, top_p=0.25)
    out = prepare_probs(tied, params)
    assert out.tolist() == [[1.0, 0.0, 0.0, 0.0]] * 2
    mixed = [params, SamplingParams(temperature=0.8, top_k=2, top_p=0.25)]
    assert sample_from_logits(tied, mixed, tp_group=tp).tolist() == [0, 0]
    # Scalar and batched Top-K + Top-P: enforce the top-k threshold before p.
    vals = torch.tensor([[3.0, 2.0, 1.0, 0.0]], device=device)
    params = SamplingParams(temperature=1.0, top_k=2, top_p=0.7)
    assert prepare_probs(vals, params).tolist() == [[1.0, 0.0, 0.0, 0.0]]


def _rng_and_ownership(tp, device):
    keys = {_philox_seed(i, stream, tp) for i in range(1, 1001) for stream in (1, 2, 3)}
    assert len(keys) == 3000
    width = 512
    x = torch.zeros((128, width), device=device, dtype=torch.bfloat16)
    opts = dict(
        temperature=0.6,
        shard_start=tp.rank_in_group * width,
        vocab_size=tp.world_size * width,
        tp_group=tp,
    )
    for p in (1.0, 0.95):
        draws = [sample(x, seed=i, top_p=p, **opts) for i in range(4, 9)]
        assert torch.equal(draws[0], sample(x, seed=4, top_p=p, **opts))
        for a, b in zip(draws, draws[1:]):
            assert a.data_ptr() != b.data_ptr() and (a != b).sum() > 96
        _agree(tp, torch.stack(draws))
    # p(draft)=0.5: acceptance uniforms must also change on consecutive steps.
    x.fill_(-torch.inf)
    if tp.is_first_rank:
        x[:, :2] = 0
    drafts = torch.zeros((32, 3), dtype=torch.long, device=device)
    results = [reject(x, drafts, seed=i, top_p=0.95, **opts) for i in range(4, 8)]
    for (n, a), (m, b) in zip(results, results[1:]):
        assert n.data_ptr() != m.data_ptr() and a.data_ptr() != b.data_ptr()
        assert (n != m).any()
    _agree(tp, torch.stack([n for n, _ in results]))
    # Keep step A's outputs live across B, including a delayed D2H transfer.
    first = sample(x, seed=4, top_p=0.95, **opts)
    snapshot = first.clone()
    main = torch.cuda.current_stream(device)
    copy = torch.cuda.Stream(device)
    lengths = torch.ones_like(first)
    model_out = ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])
    with torch.cuda.stream(copy):
        torch.cuda._sleep(10000000)
    output = AsyncOutput(model_out, first[:, None], lengths, main, copy)
    second = sample(x, seed=23, top_p=0.95, **opts)
    assert (snapshot != second).any()
    assert output.get_output().sampled_token_ids == snapshot[:, None].tolist()


def _tied_distribution(tp, device):
    # Five equal scores across ranks. Only the first four IDs belong to p=0.8.
    # A large constant shift must not erase the FP32 Gumbel noise.
    width = 256
    start = tp.rank_in_group * width
    vocab = width * tp.world_size
    ids = [0, vocab // 4, vocab // 2, 3 * vocab // 4, vocab - 1]
    x = torch.full((4096, width), -torch.inf, device=device, dtype=torch.bfloat16)
    for token in ids:
        if start <= token < start + width:
            x[:, token - start] = 1e8
    kw = dict(
        temperature=0.6, top_p=0.8, seed=17, tp_group=tp, shard_start=start, vocab_size=vocab
    )
    plain = sample(x, **kw)
    drafts = torch.zeros((1024, 3), dtype=torch.long, device=device)
    lengths, tokens = reject(x, drafts, **kw)
    assert abs((lengths > 1).float().mean().item() - 0.25) < 0.06
    for result in (plain, tokens[:, 0]):
        _agree(tp, result)
        hist = torch.bincount(result, minlength=vocab)[ids[:4]]
        assert int(hist.sum()) == result.numel()
        assert (hist.float() / result.numel() - 0.25).abs().max().item() < 0.06


def _seeded_batches(tp, device):
    # Run real TP collectives. Seeded requests also stay on the TP-sharded path.
    head = ParallelLMHead(512 * tp.world_size, 16, device=device)
    head.weight.data.zero_()
    buffers = InputBuffers(16, 4, device)
    sampler = Sampler(4, device, is_tp_leader=tp.is_first_rank)
    verifier = RejectionSampler()
    prefill = torch.zeros(5, device=device, dtype=torch.int32)
    for seeded in ((1234,), (1234, None), (None, None)):
        b = len(seeded)
        for k in (0, 3):
            for i, seed in enumerate(seeded, 1):
                sampler.add_request(i, SamplingParams(temperature=0.6, top_p=0.95, seed=seed))
            start = np.arange(b + 1, dtype=np.int32) * (1 + k)
            fields = SimpleNamespace(
                num_reqs=b,
                num_tokens=b * (1 + k),
                has_prefill=False,
                idx_mapping_np=np.arange(1, b + 1),
                idx_mapping=torch.arange(1, b + 1, device=device),
                is_prefilling_np=np.zeros(b, dtype=bool),
                num_computed_prefill_tokens_np=np.ones(b, dtype=np.int32),
                num_scheduled_tokens=np.full(b, k + 1),
                prefill_len_np=np.ones(b, dtype=np.int32),
                cu_num_logits_np=start,
                cu_num_logits=torch.tensor(start, device=device),
                seq_lens=torch.full((b,), k + 2, dtype=torch.int32, device=device),
                num_draft_tokens_per_req=[k] * b,
                logits_indices=torch.arange(b * (k + 1), device=device),
                input_ids=torch.zeros(b * (k + 1), dtype=torch.int32, device=device),
            )
            hidden = torch.ones((b * (k + 1), 16), dtype=torch.bfloat16, device=device)
            with patch.object(head, "compute_logits", wraps=head.compute_logits) as gather:
                if k:
                    out = verifier.sample_batch(
                        hidden, fields, head, sampler.sampling_states, prefill, buffers
                    )
                else:
                    out = sampler.sample_batch(hidden, fields, head, prefill, buffers)
                assert not gather.called
            _agree(tp, out.num_sampled)
            used = torch.arange(k + 1, device=device)[None, :] < out.num_sampled[:, None]
            _agree(tp, out.sampled_token_ids.masked_fill(~used, -1))


def _packed_requests(tp, device):
    """Real MRV2 layout, including non-contiguous prompt rows and slot reuse."""
    vocab = 1024
    head = ParallelLMHead(vocab, 16, device=device)
    full = torch.zeros((vocab, 16), dtype=torch.bfloat16, device=device)
    # Column 0: unique winner on last shard. Column 1: tie across shards.
    full[-1, 0] = 100
    full[0, 1] = full[-1, 1] = 100
    full[7, 2] = 100
    full[0, 3], full[-1, 3], full[7, 3] = 3, 2, 1
    head.weight.copy_(full.chunk(tp.world_size)[tp.rank_in_group])
    sampler = Sampler(12, device, is_tp_leader=tp.is_first_rank)
    buffers = InputBuffers(96, 12, device)
    params = {
        1: SamplingParams(temperature=0.0),
        2: SamplingParams(temperature=0.7, seed=42, top_p=0.5),
        3: SamplingParams(temperature=1.2, min_p=0.4, seed=2**62 + 42),
        4: SamplingParams(temperature=0.9, top_p=0.8, seed=0),
        5: SamplingParams(temperature=0.8, top_p=0.95),
        6: SamplingParams(temperature=1.0, seed=123, top_k=2, top_p=0.7),
        7: SamplingParams(temperature=0.0),
        8: SamplingParams(temperature=1.0, seed=71),
        9: SamplingParams(temperature=1.0, seed=71 + (1 << 32)),
    }
    for slot, p in params.items():
        sampler.add_request(slot, p, rng_seed=992 if p.seed is None else None)
    # (draft IDs, features of the actual LM rows, number of skipped prompt rows)
    specs = {
        1: ([1023, 0, 7], [0, 2, 2, 1], 0),  # greedy mismatch at j=1
        2: ([0, 0], [1, 1, 2], 0),           # boundary p=0.5 excludes the higher ID
        3: ([0], [0, 4], 0),                 # excluded draft on a different TP shard
        4: ([], [4], 5),                     # intermediate prompt
        5: ([], [2], 3),                     # final prompt
        6: ([0], [3, 3], 0),                 # K filter before P
        7: ([], [1], 0),                     # greedy tie
        8: ([], [4], 0),
        9: ([], [4], 0),
    }

    def run(order, pos=48):
        ids, indices, features, offsets, lengths = [], [], [], [0], []
        prefill = [0] * 13
        for slot in order:
            draft, cols, skip = specs[slot]
            ids.extend([31] * skip)
            indices.extend(range(len(ids), len(ids) + len(cols)))
            ids.extend([17] + draft)
            features.extend(cols)
            offsets.append(len(features))
            lengths.append(pos + len(draft))
            if skip:
                prefill[slot] = pos + int(slot == 4)
        slots = np.asarray(order)
        lens = np.asarray(lengths, dtype=np.int32)
        prompts = np.asarray(prefill, dtype=np.int32)[slots]
        scheduled = np.array([len(specs[i][1]) + specs[i][2] for i in order])
        fields = SimpleNamespace(
            num_reqs=len(order), has_prefill=bool(prompts.any()),
            num_computed_prefill_tokens_np=np.minimum(lens - scheduled, prompts),
            num_scheduled_tokens=scheduled, prefill_len_np=prompts,
            idx_mapping_np=slots, idx_mapping=torch.tensor(slots, device=device),
            input_ids=torch.tensor(ids, dtype=torch.int32, device=device),
            logits_indices=torch.tensor(indices, device=device),
            seq_lens=torch.tensor(lens, device=device),
            cu_num_logits_np=np.array(offsets, dtype=np.int32),
            cu_num_logits=torch.tensor(offsets, device=device, dtype=torch.int32),
        )
        hidden = torch.eye(16, dtype=torch.bfloat16, device=device)[features]
        with patch.object(head, "compute_logits", side_effect=AssertionError("full gather")), \
             patch.object(head, "gather_from_shard", side_effect=AssertionError("full gather")), \
             patch.object(tp, "all_gather_single", wraps=tp.all_gather_single) as gather:
            out = sampler.sample_batch(
                hidden, fields, head, torch.tensor(prefill, device=device), buffers
            )
        shapes = [tuple(c.args[0].shape) for c in gather.call_args_list]
        if tp.world_size > 1 and any(i not in (1, 4, 7) for i in order):
            assert (len(features), 7) in shapes, shapes
            assert all(shape[-1] in (2, 7, 256) for shape in shapes), shapes
        used = torch.arange(out.sampled_token_ids.size(1), device=device) < out.num_sampled[:, None]
        _agree(tp, out.sampled_token_ids.masked_fill(~used, -1))
        _agree(tp, torch.stack([out.num_sampled, out.num_rejected]))
        return {
            i: (tokens[:n], rejected)
            for i, tokens, n, rejected in zip(
                order, out.sampled_token_ids.tolist(), out.num_sampled.tolist(),
                out.num_rejected.tolist(),
            )
        }

    expected = {
        1: ([1023, 7], 2), 2: ([0, 0, 7], 0), 3: ([1023], 1),
        4: ([], 0), 5: ([7], 0), 6: ([0, 0], 0), 7: ([0], 0),
    }
    assert run(list(expected)) == expected
    assert run(list(reversed(expected))) == expected
    for subset in ([1, 7], [7], [2, 3, 1, 5, 4], [4], [5], [6]):
        assert run(subset) == {i: expected[i] for i in subset}

    # Both high seed bits and high counter bits must matter. A 64-position
    # displacement is 2**32 in our Philox counter layout.
    a = run([8, 9])
    assert a[8] != a[9] and a[8] != run([8], 112)[8]
    assert a[8] == run([4, 2, 8, 1, 6])[8]
    sampler.remove_request(9)
    sampler.add_request(9, params[8])
    assert run([9])[9] == a[8]

    # Same two-way stochastic verification, rebatched and with another K.
    specs[8] = ([0, 0, 0, 0], [1, 1, 1, 1, 1], 0)
    results = []
    for pos in range(100000, 100016):
        first = run([8], pos)[8]
        assert first == run([2, 1, 8, 5, 9], pos)[8]
        results.append(first[1])
    assert len(set(results)) > 1
    if tp.is_first_rank:
        print("PASS: packed K=0..4, mixed params, prompt masking, TP payload and request RNG")


def _ragged_distribution(tp, device):
    """Nonuniform target marginals, acceptance and residuals for four row policies."""
    trials, vocab = 4096, 128
    ks = [0, 1, 2, 4]
    policies = [
        SamplingParams(temperature=0.55),
        SamplingParams(temperature=1.4, top_p=0.88),
        SamplingParams(temperature=0.8, min_p=0.32),
        SamplingParams(temperature=1.1, top_p=0.97, top_k=3),
    ]
    slots = np.tile(np.arange(1, 5), trials)
    sizes = np.asarray(ks, dtype=np.int32)[slots - 1] + 1
    offsets = np.concatenate(([0], sizes.cumsum())).astype(np.int32)
    n = int(offsets[-1])
    sampler = Sampler(4, device, is_tp_leader=tp.is_first_rank)
    for i, p in enumerate(policies, 1):
        sampler.add_request(i, p, rng_seed=3000 + i)
    # Each slot represents a sequence, with observations separated by 8 positions.
    lengths = np.repeat(np.arange(trials) * 8 + 100, 4) + sizes - 1
    batch = SimpleNamespace(
        num_reqs=len(slots), has_prefill=False,
        idx_mapping_np=slots, idx_mapping=torch.tensor(slots, device=device),
        input_ids=torch.zeros(n, dtype=torch.int32, device=device),
        logits_indices=torch.arange(n, device=device),
        seq_lens=torch.tensor(lengths, device=device, dtype=torch.int32),
        cu_num_logits_np=offsets, cu_num_logits=torch.tensor(offsets, device=device),
    )
    prompt = torch.zeros(5, device=device, dtype=torch.int32)
    data = SamplingMetadata.build(batch, sampler.sampling_states, prompt)
    ids = [0, 33, 68, 127]
    x = torch.full((1, vocab), -torch.inf, device=device, dtype=torch.bfloat16)
    x[0, ids] = torch.tensor([0.5, 1.0, 0.25, -0.25], dtype=x.dtype, device=device)
    width = vocab // tp.world_size
    local = x.chunk(tp.world_size, 1)[tp.rank_in_group].expand(n, -1).contiguous()

    def draw(logits, group, start):
        return tp_sample_packed(logits, data.rows, data.cu, data.width, start, vocab, group)

    count, tok = draw(local, tp, tp.rank_in_group * width)
    _agree(tp, count)
    _agree(tp, tok[:, 0])
    # Identical FP32 inputs use the stable-sort compatibility path.
    fp_count, fp_tok = draw(local.float(), tp, tp.rank_in_group * width)
    assert torch.equal(fp_count, count)
    mask = torch.arange(data.width, device=device) < count[:, None]
    assert torch.equal(fp_tok[mask], tok[mask])
    if tp.world_size > 1:
        single_count, single_tok = draw(x.expand(n, -1).contiguous(), None, 0)
        assert torch.equal(single_count, count)
        assert torch.equal(single_tok[mask], tok[mask])
    errors = []
    for i, p in enumerate(policies):
        prob = prepare_probs(x, p)[0]
        first = tok[i::4, 0]
        freq = torch.bincount(first, minlength=vocab) / trials
        errors.append(float((freq - prob).abs().max()))
        assert not ((freq > 0) & (prob == 0)).any()
        if ks[i]:
            accepted = count[i::4] > 1
            assert torch.equal(accepted, first == 0)
            assert abs(accepted.float().mean().item() - prob[0].item()) < 0.035
            residual = torch.bincount(first[~accepted], minlength=vocab) / (~accepted).sum()
            expected = prob.clone()
            expected[0] = 0
            expected /= expected.sum()
            assert (residual - expected).abs().max() < 0.04
    assert max(errors) < 0.035, errors
    if tp.is_first_rank:
        print(f"PASS: {len(slots)} ragged trials, max first-token error {max(errors):.5f}")


@torch.inference_mode()
def test_tp_radix_sampling():
    n = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if n > 1:
        dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        tp = parallel_state.GroupCoordinator(list(range(n)), local, rank, dist.group.WORLD)
        with patch.object(parallel_state, "_TP", tp):
            _masks(tp, device)
            _rng_and_ownership(tp, device)
            _seeded_batches(tp, device)
            _tied_distribution(tp, device)
            _packed_requests(tp, device)
            _ragged_distribution(tp, device)
        if rank == 0:
            print(f"PASS: TP{n} radix, rejection, RNG, async copy and seeded routing")
    finally:
        if n > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    test_tp_radix_sampling()
