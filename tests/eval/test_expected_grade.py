"""Oracle tests for expected-grade scoring (independent of module internals)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cosynth.eval.scoring.expected_grade import (
    expected_grade,
    expected_grade_from_logits,
    mean_of_samples,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / e.sum()


def test_point_mass_on_five():
    assert expected_grade([0, 0, 0, 0, 1]) == 5.0


def test_point_mass_on_one():
    assert expected_grade([1, 0, 0, 0, 0]) == 1.0


def test_uniform_is_three():
    # Independent: mean of {1,2,3,4,5} under uniform = 3.
    assert expected_grade([0.2] * 5) == pytest.approx(3.0)


def test_hand_computed_mixture():
    # 0.5 on 4 and 0.5 on 5 → 4.5
    assert expected_grade([0, 0, 0, 0.5, 0.5]) == pytest.approx(4.5)


def test_logits_match_independent_softmax_expectation():
    logits = np.array([0.1, -1.0, 2.0, 0.5, -0.2], dtype=np.float64)
    probs = _softmax(logits)
    oracle = float(np.dot(np.arange(1, 6), probs))
    assert expected_grade_from_logits(logits) == pytest.approx(oracle)


def test_rejects_unnormalized_probs():
    with pytest.raises(ValueError, match="sum to 1"):
        expected_grade([0.5, 0.5, 0.5, 0, 0])


def test_rejects_negative_probs():
    with pytest.raises(ValueError, match="non-negative"):
        expected_grade([-0.1, 0.3, 0.3, 0.3, 0.2])


def test_mean_of_five_samples():
    # Independent arithmetic mean.
    samples = [4, 5, 4, 5, 5]
    assert mean_of_samples(samples) == pytest.approx(4.6)


def test_mean_of_samples_enforces_count_and_range():
    with pytest.raises(ValueError, match="expected 5"):
        mean_of_samples([1, 2, 3])
    with pytest.raises(ValueError, match="not in grades"):
        mean_of_samples([1, 2, 3, 4, 6])


def test_expected_grade_bounds():
    rng = np.random.default_rng(0)
    for _ in range(50):
        logits = rng.normal(size=5)
        value = expected_grade_from_logits(logits)
        assert 1.0 - 1e-9 <= value <= 5.0 + 1e-9
        assert math.isfinite(value)
