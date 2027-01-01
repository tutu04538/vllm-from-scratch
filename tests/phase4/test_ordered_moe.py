"""GPU checks for ordered MoE reductions. No model checkpoint required."""
import pytest
import torch

from dsv4_vllm.kernels.sm120_fp4_ops import sm120_fp4_ops


@pytest.mark.parametrize("k", [1, 6, 8])
def test_ordered_local_sum(k):
    ops = sm120_fp4_ops()
    m, h = 17, 1024
    ids = torch.randint(27, 70, (m, k), device="cuda", dtype=torch.int32)
    ids[0].fill_(-1)
    ids[1].fill_(32)
    data = torch.randn(m, k, h, device="cuda", dtype=torch.bfloat16)
    data[(ids < 32) | (ids >= 64)] = torch.nan
    expected = torch.zeros(m, h, device="cuda", dtype=torch.float32)
    for i in range(k):
        expected += data[:, i].nan_to_num()
    out = torch.empty_like(expected, dtype=torch.bfloat16)
    ops.ordered_local_sum(data.view(-1, h), ids, out, 32, 32)
    assert torch.equal(out, expected.bfloat16())

    # Replay after routing changes. Masked rows contain stale values and
    # must not be read, including when a whole rank has no work.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.ordered_local_sum(data.view(-1, h), ids, out, 32, 32)
    ids.fill_(-1)
    data.fill_(torch.nan)
    graph.replay()
    assert out.count_nonzero().item() == 0


@pytest.mark.parametrize("k", [6, 8])
def test_ordered_prefill_inverse(k):
    ops = sm120_fp4_ops()
    m, h, first, local, align = 257, 512, 32, 4, 128
    ids = torch.randint(28, 39, (m, k), device="cuda", dtype=torch.int32)
    ids[0].fill_(-1)
    ids[1].fill_(first)
    capacity = ids.numel() + local * align
    slots = ids.numel()
    sorted_ids = ids.new_empty(capacity)
    experts = ids.new_empty((capacity + align - 1) // align)
    padded = ids.new_empty(1)
    inverse = torch.full_like(ids, -99)
    weights = torch.randn(m, k, device="cuda")
    data = torch.randn(slots, h, device="cuda", dtype=torch.bfloat16)
    expected = torch.zeros(m, h, device="cuda")
    valid = (ids >= first) & (ids < first + local)
    weighted = (data.view(m, k, h).float() * weights[..., None]).bfloat16()
    for j in range(k):
        expected += torch.where(valid[:, j, None], weighted[:, j], 0).float()

    for _ in range(4):
        ops.fast_align_local(ids, sorted_ids, experts, padded, first, local, align, inverse)
        n = int(padded.item())
        assert 0 < n <= capacity and n % align == 0
        assert (inverse[~valid] == -1).all()
        assert torch.equal(sorted_ids[inverse[valid].long()],
                           torch.arange(slots, device="cuda", dtype=torch.int32)[valid.flatten()])
        # Populate padded output via the forward map, independently of inverse.
        permuted = torch.full((n, h), torch.nan, device="cuda", dtype=torch.bfloat16)
        order = sorted_ids[:n]
        permuted[order < slots] = data[order[order < slots].long()]
        out = torch.empty_like(expected, dtype=torch.bfloat16)
        ops.ordered_prefill_sum(permuted, inverse, weights, out)
        assert torch.equal(out, expected.bfloat16())

    ids.fill_(-1)
    ops.fast_align_local(ids, sorted_ids, experts, padded, first, local, align, inverse)
    assert padded.item() == 0 and (inverse == -1).all()


@pytest.mark.parametrize("ep", [2, 4, 8, 16])
def test_dedup_return_rows(ep):
    ops = sm120_fp4_ops()
    m, k, h = 285, 6, 512
    local = 256 // ep
    ids = torch.randint(0, 256, (m, k), device="cuda", dtype=torch.int32)
    ids[0].fill_(-1)
    ids[1].fill_(local)  # All routes to one rank must produce one return row.
    meta = ids.new_empty(ep, 1 + local)
    send = torch.empty(m * ep, device="cuda", dtype=torch.int64)
    returns = ids.new_empty(m, ep)
    values = torch.randn(m, ep, h, device="cuda", dtype=torch.bfloat16)
    expected = torch.zeros(m, h, device="cuda", dtype=torch.float32)
    mask = torch.stack([(ids // local == r).any(dim=1) for r in range(ep)], dim=1)
    for rank in range(ep):
        expected += torch.where(mask[:, rank, None], values[:, rank], 0).float()

    for _ in range(3):
        ops.ep_dedup_meta(ids, meta, send, ep, local, returns)
        assert torch.equal(returns >= 0, mask)
        assert torch.equal(meta[:, 0], mask.sum(0))
        # Build the simulated A2A reply from forward sends only. Token order
        # within each destination may change between invocations.
        ranks = torch.repeat_interleave(torch.arange(ep, device="cuda"), meta[:, 0])
        tokens = send[:len(ranks)]
        assert torch.equal(returns[tokens, ranks], torch.arange(len(ranks), device="cuda"))
        replies = values[tokens, ranks].contiguous()
        out = torch.empty_like(expected, dtype=torch.bfloat16)
        ops.ordered_rank_sum(replies, returns, out)
        assert torch.equal(out, expected.bfloat16())

    ids.fill_(-1)
    ops.ep_dedup_meta(ids, meta, send, ep, local, returns)
    assert (returns == -1).all() and not meta.any()
    ops.ordered_rank_sum(replies[:0], returns, out)
    assert out.count_nonzero().item() == 0
