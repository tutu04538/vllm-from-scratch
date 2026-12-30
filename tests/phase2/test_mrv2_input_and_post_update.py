"""Unit tests for upstream-aligned MRV2 ForwardContext, RequestState, SamplingStates,
sort_batch_req_ids, _prepare_inputs_kernel, get_num_sampled_and_rejected, and post_update.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from dsv4_vllm.forward_context import get_forward_context, set_forward_context
from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.sample.states import SamplingStates
from dsv4_vllm.v1.worker.gpu.input_batch import (
    InputBuffers,
    get_num_sampled_and_rejected,
    post_update,
    sort_batch_req_ids,
)
from dsv4_vllm.v1.worker.gpu.states import RequestState


def test_forward_context_nesting() -> None:
    with set_forward_context("outer"):
        assert get_forward_context().attn_metadata == "outer"
        with set_forward_context("inner"):
            assert get_forward_context().attn_metadata == "inner"
        assert get_forward_context().attn_metadata == "outer"
    print("[PASS] test_forward_context_nesting")


def test_sort_batch_req_ids_ordering() -> None:
    ordered = sort_batch_req_ids(
        num_tokens_per_req={"pf_long": 512, "dec_spec": 4, "pf_short": 16, "dec_std": 1},
        draft_tokens={"dec_spec": [1, 2, 3]},
        decode_query_len=4,
    )
    assert ordered == ["dec_spec", "dec_std", "pf_short", "pf_long"], f"got {ordered}"
    print("[PASS] test_sort_batch_req_ids_ordering")


def test_mrv2_upstream_kernels_lifecycle() -> None:
    assert "vllm" not in sys.modules
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    states = RequestState(
        max_num_reqs=8,
        max_model_len=64,
        max_spec_tokens=4,
        device=device,
    )
    sampling_states = SamplingStates(max_num_reqs=8, device=device, is_tp_leader=True)
    bufs = InputBuffers(max_tokens=64, max_requests=8, device=device)

    # Add req A (10-token prompt, uncached) and req B (8-token prompt, 4-token APC hit).
    toks_a = [100 + i for i in range(10)]
    toks_b = [200 + i for i in range(8)]
    slot_a = states.add_request("A", toks_a, num_computed_tokens=0)
    slot_b = states.add_request("B", toks_b, num_computed_tokens=4)
    sampling_states.add_request(slot_a, SamplingParams(temperature=0.0))
    sampling_states.add_request(slot_b, SamplingParams(temperature=0.6, top_p=0.95, seed=42))
    states.apply_staged_writes()
    sampling_states.apply_staged_writes()

    assert int(states.prefill_len.np[slot_a]) == 10
    assert int(states.prefill_len.np[slot_b]) == 8
    assert abs(float(sampling_states.temperature.gpu[slot_b].item()) - 0.6) < 1e-5
    assert int(sampling_states.seeds.gpu[slot_b].item()) == 42

    # Step 1: A non-final chunk [0..3], B final chunk [4..7], padded to 12.
    idx_u = bufs.copy_idx_mapping_uva(np.array([slot_a, slot_b], dtype=np.intp))
    qsl_u = bufs.copy_query_start_loc_uva(np.array([0, 4, 8], dtype=np.int32))
    cnl_u = bufs.copy_cu_num_logits_uva(np.array([0, 1, 2], dtype=np.int32))
    seq_lens, logits_idx = bufs.prepare_inputs_gpu(
        idx_mapping=idx_u,
        query_start_loc=qsl_u,
        cu_num_logits=cnl_u,
        active_tokens=8,
        padded_tokens=12,
        total_num_logits=2,
        all_token_ids_uva=states.all_token_ids.gpu,
        prefill_len_uva=states.prefill_len.gpu,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        draft_tokens_gpu=states.draft_tokens_gpu,
    )
    assert bufs.input_ids[:8].tolist() == [100, 101, 102, 103, 204, 205, 206, 207]
    assert bufs.positions[:8].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert bufs.is_padding[:8].tolist() == [False] * 8
    assert bufs.is_padding[8:12].tolist() == [True] * 4
    assert seq_lens.tolist() == [4, 8]
    assert logits_idx.tolist() == [3, 7]

    # Upstream get_num_sampled_and_rejected automatically zeroes A (seq_len=4 < prefill_len=10)!
    ns, nr = get_num_sampled_and_rejected(
        bufs.ones_reqs[:2],
        seq_lens,
        cnl_u,
        idx_u,
        states.prefill_len.gpu,
    )
    assert ns.tolist() == [0, 1], f"expected [0, 1], got {ns.tolist()}"
    assert nr.tolist() == [0, 0], f"expected [0, 0], got {nr.tolist()}"

    # Single unified post_update handles BOTH non-final A and final B!
    post_update(
        idx_u,
        states.num_computed_tokens.gpu,
        states.last_sampled_tokens_gpu,
        torch.tensor([[0], [901]], dtype=torch.long, device=device),
        ns,
        nr,
        qsl_u,
    )
    assert int(states.num_computed_tokens.gpu[slot_a].item()) == 4
    assert int(states.num_computed_tokens.gpu[slot_b].item()) == 8
    assert int(states.last_sampled_tokens_gpu[slot_b].item()) == 901

    # Step 2: Mixed batch — B DSpark verify K=3 (slot_b first per sort_batch_req_ids!) + A mid-chunk [4..7].
    states.draft_tokens_gpu[slot_b, :3] = torch.tensor([902, 903, 904], dtype=torch.int32, device=device)
    idx_u = bufs.copy_idx_mapping_uva(np.array([slot_b, slot_a], dtype=np.intp))
    qsl_u = bufs.copy_query_start_loc_uva(np.array([0, 4, 8], dtype=np.int32))
    cnl_u = bufs.copy_cu_num_logits_uva(np.array([0, 4, 5], dtype=np.int32))
    seq_lens, logits_idx = bufs.prepare_inputs_gpu(
        idx_mapping=idx_u,
        query_start_loc=qsl_u,
        cu_num_logits=cnl_u,
        active_tokens=8,
        padded_tokens=8,
        total_num_logits=5,
        all_token_ids_uva=states.all_token_ids.gpu,
        prefill_len_uva=states.prefill_len.gpu,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        draft_tokens_gpu=states.draft_tokens_gpu,
    )
    assert bufs.input_ids[:8].tolist() == [901, 902, 903, 904, 104, 105, 106, 107]
    assert bufs.positions[:8].tolist() == [8, 9, 10, 11, 4, 5, 6, 7]
    assert seq_lens.tolist() == [12, 8]
    assert logits_idx.tolist() == [0, 1, 2, 3, 7]

    # B accepts 2 drafts + bonus (raw n_emit=3); A is still non-final (seq_len=8 < 10 -> masked to 0!).
    ns, nr = get_num_sampled_and_rejected(
        torch.tensor([3, 1], dtype=torch.long, device=device),
        seq_lens,
        cnl_u,
        idx_u,
        states.prefill_len.gpu,
    )
    assert ns.tolist() == [3, 0]
    assert nr.tolist() == [1, 0]
    post_update(
        idx_u,
        states.num_computed_tokens.gpu,
        states.last_sampled_tokens_gpu,
        torch.tensor([[902, 903, 999, 0], [0, 0, 0, 0]], dtype=torch.long, device=device),
        ns,
        nr,
        qsl_u,
    )
    assert int(states.num_computed_tokens.gpu[slot_b].item()) == 11
    assert int(states.last_sampled_tokens_gpu[slot_b].item()) == 999
    assert int(states.num_computed_tokens.gpu[slot_a].item()) == 8

    # Step 3: Preemption & re-admission of A with longer all_token_ids (12 tokens, 8 cached).
    freed = states.remove_request("A")
    assert freed == slot_a
    sampling_states.remove_request(slot_a)
    slot_a2 = states.add_request("A", toks_a + [888, 889], num_computed_tokens=8)
    assert slot_a2 == slot_a
    states.apply_staged_writes()

    idx_u = bufs.copy_idx_mapping_uva(np.array([slot_a2], dtype=np.intp))
    qsl_u = bufs.copy_query_start_loc_uva(np.array([0, 4], dtype=np.int32))
    cnl_u = bufs.copy_cu_num_logits_uva(np.array([0, 1], dtype=np.int32))
    seq_lens, logits_idx = bufs.prepare_inputs_gpu(
        idx_mapping=idx_u,
        query_start_loc=qsl_u,
        cu_num_logits=cnl_u,
        active_tokens=4,
        padded_tokens=4,
        total_num_logits=1,
        all_token_ids_uva=states.all_token_ids.gpu,
        prefill_len_uva=states.prefill_len.gpu,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        draft_tokens_gpu=states.draft_tokens_gpu,
    )
    assert bufs.input_ids[:4].tolist() == [108, 109, 888, 889]
    assert bufs.positions[:4].tolist() == [8, 9, 10, 11]
    assert seq_lens.tolist() == [12]
    assert logits_idx.tolist() == [3]
    print("[PASS] test_mrv2_upstream_kernels_lifecycle")


if __name__ == "__main__":
    test_forward_context_nesting()
    test_sort_batch_req_ids_ordering()
    test_mrv2_upstream_kernels_lifecycle()
    print("ALL UPSTREAM-ALIGNED MRV2 TESTS PASSED!")

