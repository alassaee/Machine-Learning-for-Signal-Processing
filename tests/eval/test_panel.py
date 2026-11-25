"""Oracle tests for z-normalization and panel aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from cosynth.eval.scoring.panel import (
    aggregate_panel,
    leave_one_judge_out,
    ranking_from_scores,
    z_normalize,
)


def test_z_normalize_mean_zero_std_one():
    x = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    z = z_normalize(x)
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.std(ddof=0) == pytest.approx(1.0, abs=1e-12)
    # Independent oracle: (x - mean) / std
    oracle = (x - x.mean()) / x.std(ddof=0)
    np.testing.assert_allclose(z, oracle)


def test_z_normalize_constant_is_zero():
    z = z_normalize([4.0, 4.0, 4.0])
    np.testing.assert_array_equal(z, np.zeros(3))


def test_panel_average_of_z_scores():
    judges = {
        "qwen": [1.0, 2.0, 3.0],
        "af3": [10.0, 20.0, 30.0],  # affine of qwen → identical z
    }
    out = aggregate_panel(judges)
    z_q = z_normalize(judges["qwen"])
    np.testing.assert_allclose(out["panel"], z_q)
    np.testing.assert_allclose(out["per_judge_z"]["qwen"], out["per_judge_z"]["af3"])


def test_leave_one_out_drops_outlier_judge_effect():
    # One aligned judge + one exact reverse-ranked judge.
    # Full panel z-scores cancel to ~0; removing the reverse judge restores the
    # aligned ranking — an observable leave-one-out effect.
    good = np.array([1.0, 2.0, 3.0, 4.0])
    outlier = np.array([4.0, 3.0, 2.0, 1.0])
    full = aggregate_panel({"good": good, "out": outlier})["panel"]
    without = leave_one_judge_out({"good": good, "out": outlier})
    expected_rank = ranking_from_scores(z_normalize(good))
    assert ranking_from_scores(without["out"]) == expected_rank
    assert ranking_from_scores(full) != ranking_from_scores(without["out"])
    # Panel without the good judge follows the outlier ranking.
    assert ranking_from_scores(without["good"]) == ranking_from_scores(
        z_normalize(outlier)
    )


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="length"):
        aggregate_panel({"a": [1, 2], "b": [1, 2, 3]})


def test_leave_one_out_requires_two_judges():
    with pytest.raises(ValueError, match="at least two"):
        leave_one_judge_out({"only": [1.0, 2.0]})
