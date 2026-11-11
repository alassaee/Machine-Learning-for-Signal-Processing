import torch
import torch.nn.functional as F

from cosynth.eval.retrieval import prior_metrics, recall_among_candidates, recall_at_k


def test_recall_is_perfect_when_queries_equal_keys():
    keys = F.normalize(torch.randn(20, 8), dim=-1)
    assert recall_at_k(keys, keys) == {"R@1": 1.0, "R@10": 1.0}
    assert recall_among_candidates(keys, keys) == 1.0


def test_recall_among_candidates_is_near_chance_for_random_vectors():
    torch.manual_seed(0)
    recall = recall_among_candidates(torch.randn(500, 32), torch.randn(500, 32), k=10, n_candidates=100)
    assert 0.05 < recall < 0.16


def test_prior_metrics_for_identical_samples():
    targets = F.normalize(torch.randn(4, 8), dim=-1)
    metrics = prior_metrics(targets[:, None].expand(-1, 3, -1), targets, targets)
    assert abs(metrics["cos_mean"] - 1) < 1e-5
    assert abs(metrics["realism"] - 1) < 1e-5
    assert abs(metrics["diversity"]) < 1e-5
