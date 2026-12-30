"""Unit tests for upstream-aligned MRV2 RequestState, _prepare_inputs_kernel, and _post_update_kernel.

Verifies on real CUDA GPU (zero vllm imports):
1. GPU-side prefill vs decode/DSpark boundary detection via `base_pos >= prefill_len` (no CPU flags).
2. Staged `all_token_ids` (UVA) + `num_computed_tokens` (`StagedWriteTensor`) + `prefill_len` (`UvaBackedTensor`).
3. Unified `_post_update_kernel` across non-final chunks, final prefill, standard decode, DSpark
   partial/full accept, mixed prefill+DSpark propose-out, and preemption re-admission.
"""

from __future__ import annotations

import sys

import torch

from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.worker.gpu.input_batch import InputBuffers
from dsv4_vllm.v1.worker.gpu.states import RequestState


def test_mrv2_input_prep_and_post_update_lifecycle() -> None:
    assert "vllm" not in sys.modules
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    states = RequestState(
        max_num_reqs=8,
        max_model_len=64,
        max_spec_tokens=4,
        device=device,
        is_tp_leader=True,
    )
    bufs = InputBuffers(max_tokens=64, max_requests=8, device=device)
    sp = SamplingParams(temperature=0.0)

    # Add req A (10-token prompt, uncached) and req B (8-token prompt, 4-token APC hit).
    toks_a = [100 + i for i in range(10)]
    toks_b = [200 + i for i in range(8)]
    slot_a = states.add_request("A", toks_a, sp, num_computed_tokens=0)
    slot_b = states.add_request("B", toks_b, sp, num_computed_tokens=4)
    states.apply_staged_writes()

    assert int(states.prefill_len.np[slot_a]) == 10
    assert int(states.prefill_len.np[slot_b]) == 8
    assert int(states.num_computed_tokens_np[slot_a]) == 0
    assert int(states.num_computed_tokens_np[slot_b]) == 4
    assert int(states.num_computed_tokens.gpu[slot_a].item()) == 0
    assert int(states.num_computed_tokens.gpu[slot_b].item()) == 4

    # Step 1: A non-final chunk [0..3], B final chunk [4..7], padded to 12.
    bufs.prepare_inputs_gpu(
        slots=[slot_a, slot_b],
        offsets=[0, 4],
        counts=[4, 4],
        k_specs=[0, 0],
        active_tokens=8,
        padded_tokens=12,
        all_token_ids_uva=states.all_token_ids.gpu,
        prefill_len_uva=states.prefill_len.gpu,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        draft_tokens_gpu=states.draft_tokens_gpu,
    )
    assert bufs.input_ids[:8].tolist() == [100, 101, 102, 103, 204, 205, 206, 207]
    assert bufs.positions[:8].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert bufs.owners[:8].tolist() == [slot_a] * 4 + [slot_b] * 4
    assert bufs.is_padding[:8].tolist() == [False] * 8
    assert bufs.is_padding[8:12].tolist() == [True] * 4
    assert bufs.input_ids[8:12].tolist() == [0, 0, 0, 0]

    # Non-final post_update for A (count=4), final post_update for B (count=4, sampled=901).
    bufs.post_update(
        slots=[slot_a],
        counts=[4],
        k_specs=None,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
    )
    bufs.post_update(
        slots=[slot_b],
        counts=[4],
        k_specs=None,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        sampled_tokens=torch.tensor([901], dtype=torch.long, device=device),
        num_sampled=bufs.ones_reqs[:1],
    )
    assert int(states.num_computed_tokens.gpu[slot_a].item()) == 4
    assert int(states.num_computed_tokens.gpu[slot_b].item()) == 8
    assert int(states.last_sampled_tokens_gpu[slot_b].item()) == 901

    # Step 2: Mixed batch — A mid-chunk [4..7] (prefill) + B DSpark verify K=3 (GPU decode!).
    states.draft_tokens_gpu[slot_b, :3] = torch.tensor([902, 903, 904], dtype=torch.int32, device=device)
    bufs.prepare_inputs_gpu(
        slots=[slot_a, slot_b],
        offsets=[0, 4],
        counts=[4, 4],
        k_specs=[0, 3],
        active_tokens=8,
        padded_tokens=8,
        all_token_ids_uva=states.all_token_ids.gpu,
        prefill_len_uva=states.prefill_len.gpu,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        draft_tokens_gpu=states.draft_tokens_gpu,
    )
    assert bufs.input_ids[:8].tolist() == [104, 105, 106, 107, 901, 902, 903, 904]
    assert bufs.positions[:8].tolist() == [4, 5, 6, 7, 8, 9, 10, 11]

    # Non-final post_update for A (4 -> 8); DSpark post_update for B (K=3, n_emit=3 -> 2 drafts + bonus 999).
    bufs.post_update(
        slots=[slot_a],
        counts=[4],
        k_specs=None,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
    )
    out = bufs.post_update(
        slots=[slot_b],
        counts=[4],
        k_specs=[3],
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        sampled_tokens=torch.tensor([[902, 903, 999, 0]], dtype=torch.long, device=device),
        num_sampled=torch.tensor([3], dtype=torch.long, device=device),
        return_propose_out=True,
    )
    assert out is not None
    new_pos_b, bonus_b = out
    assert new_pos_b.tolist() == [11]
    assert bonus_b.tolist() == [999]
    assert int(states.num_computed_tokens.gpu[slot_a].item()) == 8
    assert int(states.num_computed_tokens.gpu[slot_b].item()) == 11
    assert int(states.last_sampled_tokens_gpu[slot_b].item()) == 999

    # Step 3: Mixed final prefill (A: count=2, k_spec=0) + DSpark decode (B: count=3, k_spec=2) in ONE post_update!
    states.draft_tokens_gpu[slot_b, :2] = torch.tensor([1001, 1002], dtype=torch.int32, device=device)
    bufs.prepare_inputs_gpu(
        slots=[slot_a, slot_b],
        offsets=[0, 2],
        counts=[2, 3],
        k_specs=[0, 2],
        active_tokens=5,
        padded_tokens=5,
        all_token_ids_uva=states.all_token_ids.gpu,
        prefill_len_uva=states.prefill_len.gpu,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        draft_tokens_gpu=states.draft_tokens_gpu,
    )
    assert bufs.input_ids[:5].tolist() == [108, 109, 999, 1001, 1002]
    assert bufs.positions[:5].tolist() == [8, 9, 11, 12, 13]

    out = bufs.post_update(
        slots=[slot_a, slot_b],
        counts=[2, 3],
        k_specs=[0, 2],
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        sampled_tokens=torch.tensor([[888, 0, 0], [1009, 0, 0]], dtype=torch.long, device=device),
        num_sampled=torch.tensor([1, 1], dtype=torch.long, device=device),
        return_propose_out=True,
    )
    assert out is not None
    new_pos_ab, bonus_ab = out
    assert new_pos_ab.tolist() == [10, 12]
    assert bonus_ab.tolist() == [888, 1009]
    assert int(states.num_computed_tokens.gpu[slot_a].item()) == 10
    assert int(states.num_computed_tokens.gpu[slot_b].item()) == 12
    assert int(states.last_sampled_tokens_gpu[slot_a].item()) == 888
    assert int(states.last_sampled_tokens_gpu[slot_b].item()) == 1009

    # Step 4: Both A and B now automatically take pure GPU decode branch (`base_pos >= prefill_len`).
    bufs.prepare_inputs_gpu(
        slots=[slot_a, slot_b],
        offsets=[0, 1],
        counts=[1, 1],
        k_specs=[0, 0],
        active_tokens=2,
        padded_tokens=4,
        all_token_ids_uva=states.all_token_ids.gpu,
        prefill_len_uva=states.prefill_len.gpu,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        draft_tokens_gpu=states.draft_tokens_gpu,
    )
    assert bufs.input_ids[:2].tolist() == [888, 1009]
    assert bufs.positions[:2].tolist() == [10, 12]
    bufs.post_update(
        slots=[slot_a, slot_b],
        counts=[1, 1],
        k_specs=None,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        sampled_tokens=torch.tensor([889, 1010], dtype=torch.long, device=device),
        num_sampled=bufs.ones_reqs[:2],
    )
    assert int(states.num_computed_tokens.gpu[slot_a].item()) == 11
    assert int(states.num_computed_tokens.gpu[slot_b].item()) == 13

    # Step 5: Preemption + re-admission of A with longer all_token_ids (12 tokens, 8 cached).
    freed = states.remove_request("A")
    assert freed == slot_a
    toks_a_resumed = toks_a + [888, 889]
    slot_a2 = states.add_request("A", toks_a_resumed, sp, num_computed_tokens=8)
    assert slot_a2 == slot_a
    states.apply_staged_writes()
    assert int(states.prefill_len.np[slot_a2]) == 12
    assert int(states.num_computed_tokens.gpu[slot_a2].item()) == 8

    bufs.prepare_inputs_gpu(
        slots=[slot_a2],
        offsets=[0],
        counts=[4],
        k_specs=[0],
        active_tokens=4,
        padded_tokens=4,
        all_token_ids_uva=states.all_token_ids.gpu,
        prefill_len_uva=states.prefill_len.gpu,
        num_computed_gpu=states.num_computed_tokens.gpu,
        last_sampled_gpu=states.last_sampled_tokens_gpu,
        draft_tokens_gpu=states.draft_tokens_gpu,
    )
    # Must read prefill tail [108, 109, 888, 889] from UVA (base_pos=8 < prefill_len=12).
    assert bufs.input_ids[:4].tolist() == [108, 109, 888, 889]
    assert bufs.positions[:4].tolist() == [8, 9, 10, 11]
    print("[PASS] test_mrv2_input_prep_and_post_update_lifecycle")


if __name__ == "__main__":
    test_mrv2_input_prep_and_post_update_lifecycle()
    print("ALL MRV2 INPUT & POST_UPDATE GPU TESTS PASSED!")

