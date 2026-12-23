import pytest
import torch
import torch.nn.functional as F

from cosynth.data.pairs import PairEmbeddings
from cosynth.eval.retrieval import prior_metrics
from scripts.compare_prior_variants import check_splits, fixed, metrics, neighbors, paired_delta, ridge


def test_weighted_neighbors_match_direct_computation_across_blocks():
    rng = torch.Generator().manual_seed(4)
    keys = F.normalize(torch.randn(18, 8, generator=rng))
    values = F.normalize(torch.randn(18, 5, generator=rng))
    queries = F.normalize(torch.randn(135, 8, generator=rng))
    closest, vector = neighbors(keys, values, queries, k=18, temperature=0.1)
    sim = queries @ keys.T
    assert torch.equal(closest[:, 0], values[sim.argmax(-1)])
    torch.testing.assert_close(vector, F.normalize((sim / 0.1).softmax(-1) @ values))


def test_ridge_centering_matches_regularized_least_squares():
    rng = torch.Generator().manual_seed(15)
    x, y, query = [torch.randn(*shape, generator=rng) for shape in [(20, 6), (20, 3), (12, 6)]]
    augmented = torch.cat([x, torch.ones(20, 1)], 1)
    penalty = torch.diag(torch.tensor([0.5] * 6 + [0]))
    fit = torch.linalg.solve(augmented.T @ augmented + penalty, augmented.T @ y)
    expected = F.normalize(query @ fit[:-1] + fit[-1])
    torch.testing.assert_close(ridge(x, y, query, alpha=0.5), expected)


def test_metrics_agree_with_training_protocol_and_repeated_draws():
    rng = torch.Generator().manual_seed(22)
    target = F.normalize(torch.randn(23, 6, generator=rng))
    samples = F.normalize(torch.randn(23, 4, 6, generator=rng), dim=-1)
    original = prior_metrics(samples, target, target)
    del original["realism"]
    assert metrics(samples, target) == pytest.approx(original, abs=1e-6)
    deterministic = metrics(fixed(target), target)
    assert deterministic["diversity"] == pytest.approx(0, abs=1e-6)
    assert deterministic["cos_mean"] == pytest.approx(deterministic["cos_best_of_n"])


def test_overlapping_sample_ids_are_rejected():
    rows = PairEmbeddings(["a", "b"], torch.ones(2, 3), torch.ones(2, 4))
    with pytest.raises(ValueError, match="overlap"):
        check_splits(rows, rows)


def test_paired_delta_keeps_the_same_targets():
    target = torch.eye(12)
    result = paired_delta(target, -target, target)
    assert result["cos_mean"] == {"delta": 2, "ci95": [2, 2]}
    assert result["R@10"] == {"delta": 1, "ci95": [1, 1]}
