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
from dsv4_vllm.kernels.fused_rejection_sample import _philox_seed
from dsv4_vllm.kernels.fused_rejection_sample import (
    tp_gumbel_onehot_rejection_from_local_logits as reject,
)
from dsv4_vllm.kernels.fused_rejection_sample import (
    tp_gumbel_sample_from_local_logits as sample,
)
from dsv4_vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.core.sched.output import ModelRunnerOutput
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
    # Run real TP collectives. Only rank 0 creates a Generator.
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
                assert gather.called == any(s is not None for s in seeded)
            _agree(tp, out.num_sampled)
            used = torch.arange(k + 1, device=device)[None, :] < out.num_sampled[:, None]
            _agree(tp, out.sampled_token_ids.masked_fill(~used, -1))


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
        if rank == 0:
            print(f"PASS: TP{n} radix, rejection, RNG, async copy and seeded routing")
    finally:
        if n > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    test_tp_radix_sampling()
