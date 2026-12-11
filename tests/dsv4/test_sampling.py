"""Unit tests for stochastic sampling and lossless DSpark rejection sampling."""

import pytest
import torch

from minivllm.models.deepseek_v4.sampler import (
    SamplingSpec,
    prepare_probs,
    rejection_sample_prefix,
    sample_from_logits,
)


def _devices():
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda", 0))
    return devs


@pytest.mark.parametrize("device", _devices())
def test_mixed_batch_greedy_and_seeded_determinism(device):
    logits = torch.tensor(
        [
            [0.1, 2.5, -1.0, 0.3, 0.2, 0.0],
            [1.0, 1.2, 0.8, 0.9, 1.1, 0.5],
            [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        ],
        device=device,
        dtype=torch.float32,
    )
    specs = [
        SamplingSpec(temperature=0.0),
        SamplingSpec(temperature=0.8, top_k=3, top_p=0.9, seed=123),
        SamplingSpec(temperature=0.7, min_p=0.2, seed=456),
    ]
    g1 = [
        None,
        torch.Generator(device=device).manual_seed(123),
        torch.Generator(device=device).manual_seed(456),
    ]
    g2 = [
        None,
        torch.Generator(device=device).manual_seed(123),
        torch.Generator(device=device).manual_seed(456),
    ]
    t1 = sample_from_logits(logits, specs, g1)
    t2 = sample_from_logits(logits, specs, g2)
    assert torch.equal(t1, t2)
    assert int(t1[0]) == 1
    # Row 1 top_k=3 must only pick from top-3 indices {1, 4, 0}.
    assert int(t1[1]) in {0, 1, 4}


@pytest.mark.parametrize("device", _devices())
def test_top_k_top_p_min_p_support(device):
    logits = torch.tensor([[5.0, 4.0, 2.0, -5.0, -6.0]], device=device, dtype=torch.float32)
    # top_k=2 keeps only indices {0, 1}
    p_k = prepare_probs(logits, [SamplingSpec(temperature=1.0, top_k=2)])
    assert p_k[0, 2:].sum().item() == pytest.approx(0.0, abs=1e-6)
    assert p_k[0, :2].sum().item() == pytest.approx(1.0, abs=1e-5)

    # top_p=0.5 keeps only index 0 (since softmax[0] ≈ 0.705 > 0.5)
    p_p = prepare_probs(logits, [SamplingSpec(temperature=1.0, top_p=0.5)])
    assert p_p[0, 0].item() == pytest.approx(1.0, abs=1e-5)
    assert p_p[0, 1:].sum().item() == pytest.approx(0.0, abs=1e-6)

    # min_p=0.5 keeps indices whose prob >= 0.5 * p_max (only index 0)
    p_m = prepare_probs(logits, [SamplingSpec(temperature=1.0, min_p=0.5)])
    assert p_m[0, 0].item() == pytest.approx(1.0, abs=1e-5)


def test_rejection_sampling_lossless_marginal_distribution():
    """Verify empirical first-token distribution matches exact target distribution p(x)."""
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    spec = SamplingSpec(temperature=0.8, top_k=5, top_p=0.92)
    target_logits = torch.tensor(
        [
            [2.0, 1.5, 1.0, 0.2, -0.5, -2.0],
            [0.5, 1.8, 1.2, 0.4, 0.1, -1.0],
        ],
        device=device,
        dtype=torch.float32,
    )
    # Deliberately skewed draft distribution q != p.
    draft_logits = torch.tensor(
        [[0.2, 2.4, 0.1, 1.7, -0.3, -1.0]], device=device, dtype=torch.float32
    )
    p_exact = prepare_probs(target_logits[:1], [spec])[0].cpu()
    q_prob = prepare_probs(draft_logits, [spec])

    gen = torch.Generator(device=device).manual_seed(2026)
    counts = torch.zeros(6, dtype=torch.float64)
    trials = 12000
    for _ in range(trials):
        cand = int(torch.multinomial(q_prob[0], num_samples=1, generator=gen)[0])
        out = rejection_sample_prefix(target_logits, [cand], q_prob, spec, generator=gen)
        counts[out[0]] += 1
    empirical = (counts / trials).float()
    max_diff = (empirical - p_exact).abs().max().item()
    assert max_diff < 0.02, f"max_diff={max_diff}, emp={empirical.tolist()}, exact={p_exact.tolist()}"


def test_rejection_sampling_identical_distributions_always_accepts():
    device = torch.device("cpu")
    spec = SamplingSpec(temperature=0.9, top_p=0.95)
    logits = torch.tensor(
        [[1.0, 2.0, 0.5, -1.0]] * 4, device=device, dtype=torch.float32
    )
    q = prepare_probs(logits[:3], [spec] * 3)
    gen = torch.Generator(device=device).manual_seed(7)
    for _ in range(50):
        cands = [int(torch.multinomial(q[j], 1, generator=gen)[0]) for j in range(3)]
        out = rejection_sample_prefix(logits, cands, q, spec, generator=gen)
        assert len(out) == 4 and out[:3] == cands
