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
