import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="C4 page translation runs on CUDA")
def test_batched_c4_page_indices():
    from minivllm.models.deepseek_v4.kernels.c4_page_indices import c4_page_indices

    max_len = 4093
    counts = torch.tensor([0, 1, 511, 512, 900], device="cuda", dtype=torch.int32)
    rows = len(counts)
    # Use different physical pages and non-unit column strides on every row.
    table = torch.arange(rows * 128, device="cuda", dtype=torch.int32).reshape(rows, 128)[:, ::2]
    raw = torch.arange(rows * 1024, device="cuda", dtype=torch.int32).reshape(rows, 1024)
    logical = ((raw * 37) % 1100 - 5)[:, ::2]
    ids, lens = c4_page_indices(logical, table, counts, max_len)
    last = (logical.long() * 4 + 3).clamp(0, max_len - 1)
    expected = table.gather(1, last // 64) * 16 + (last % 64) // 4
    expected = expected.masked_fill(torch.arange(512, device="cuda") >= counts[:, None], -1)
    torch.testing.assert_close(lens, counts.clamp_max(512))
    torch.testing.assert_close(ids, expected.int())
