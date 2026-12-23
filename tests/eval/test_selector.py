"""CPU-only checks with synthetic candidate scores."""

import json

import numpy as np
import pytest

from cosynth.eval.selector import compare_selections


def test_means_changes_and_tied_maxima():
    scores = np.array(
        [
            [0, 0.5, 1],  # improves to the best
            [1, 0.5, 0],  # loses the best
            [-0.5, -0.5, -1],  # switches between two equally good maxima
            [0.5, 1, 0],  # unchanged
            [0.25, 0.5, 1],  # improves without reaching the best
        ]
    )
    a = np.array([0, 0, 0, 0, 0], dtype=np.uint8)
    b = np.array([2, 1, 1, 0, 1], dtype=np.int32)
    for array in (scores, a, b):
        array.flags.writeable = False
    report = compare_selections(scores, a, b)
    assert (report["n"], report["k"]) == scores.shape
    assert report["baseline"] == pytest.approx(0.25)
    assert report["proposed"] == pytest.approx(0.4)
    assert report["delta"] == pytest.approx(0.15)
    assert report["random"] == pytest.approx(scores.mean())
    assert report["oracle"] == pytest.approx(0.7)
    assert (report["changes"], report["gains"], report["losses"], report["ties"]) == (4, 2, 1, 1)
    assert report["baseline_best_rate"] == report["proposed_best_rate"] == 0.4
    assert report["best_rate_delta"] == 0
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_paired_bootstrap_matches_direct_sampling_across_chunks():
    rng = np.random.default_rng(88)
    n, k, draws = 417, 4, 1013
    scores = rng.uniform(-1, 1, (n, k))
    a, b = rng.integers(k, size=(2, n))
    result = compare_selections(scores, a, b, seed=np.int64(3), n_bootstrap=np.int64(draws))
    assert result == compare_selections(scores, a, b, seed=3, n_bootstrap=draws)
    ids = np.random.default_rng(3).integers(n, size=(draws, n))
    x, y = scores[np.arange(n), a], scores[np.arange(n), b]
    best = scores.argmax(axis=1)
    delta_hits = (b == best).astype(float) - (a == best).astype(float)
    assert result["best_rate_delta"] == pytest.approx(delta_hits.mean())
    for key, delta in [("delta_ci95", y - x), ("best_rate_delta_ci95", delta_hits)]:
        interval = np.percentile(delta[ids].mean(axis=1), [2.5, 97.5])
        np.testing.assert_allclose(result[key], interval)


def test_unchanged_and_single_item():
    same = compare_selections(np.zeros((3, 1)), np.zeros(3, int), np.zeros(3, int))
    assert same["changes"] == same["ties"] == same["delta"] == 0
    assert same["baseline_best_rate"] == same["proposed_best_rate"] == 1
    assert same["delta_ci95"] == same["best_rate_delta_ci95"] == [0, 0]
    loss = compare_selections(np.array([[1, -1]]), np.array([0]), np.array([1]))
    assert loss["delta_ci95"] == [-2, -2]
    assert loss["best_rate_delta_ci95"] == [-1, -1]


def test_cpu_tensors_mixed_with_numpy_preserve_dtype_grad_and_contents():
    torch = pytest.importorskip("torch")
    scores = torch.tensor([[0.0, 0.5], [0.5, 0.25]], dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([1, 0])
    before = scores.detach().clone()
    result = compare_selections(scores, np.array([0, 1]), indices, n_bootstrap=20)
    assert result["delta"] == 0.375 and result["best_rate_delta"] == 1
    assert scores.requires_grad and torch.equal(before, scores.detach()) and indices.tolist() == [1, 0]
    with pytest.raises(ValueError, match="CPU"):
        compare_selections(scores, torch.empty(2, device="meta"), indices)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([1, 2]),
        np.empty((0, 4)),
        np.empty((2, 0)),
        np.empty((1, 2, 3)),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
        np.array([[1.2]]),
        np.array([[-1.01]]),
        np.array([[True]]),
        np.array([[1j]]),
        np.array([["1"]]),
    ],
)
def test_bad_scores(bad):
    with pytest.raises((ValueError, TypeError), match="reference_scores"):
        compare_selections(bad, np.array([0]), np.array([0]))


@pytest.mark.parametrize(
    "bad",
    [
        np.array([0]),
        np.zeros((2, 1), int),
        np.array([-1, 0]),
        np.array([2, 0]),
        np.array([False, True]),
        np.array([0.0, 0.5]),
        np.array([0, 2**64 - 1], dtype=np.uint64),
    ],
)
def test_bad_choices(bad):
    valid = np.array([0, 1])
    for a, b in ((bad, valid), (valid, bad)):
        with pytest.raises((ValueError, TypeError), match="baseline|proposed"):
            compare_selections(np.eye(2), a, b)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"seed": False},
        {"n_bootstrap": 0},
        {"n_bootstrap": 1.5},
    ],
)
def test_bad_bootstrap_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        compare_selections(np.eye(2), np.arange(2), np.arange(2), **kwargs)
