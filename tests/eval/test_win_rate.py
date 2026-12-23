"""Oracle tests for position-debiased pairwise win-rate."""

from __future__ import annotations

import pytest

from cosynth.eval.scoring.win_rate import (
    PairwiseVerdict,
    debiased_win_rate,
    win_rate_from_ordered_pairs,
)


def test_always_wins_both_orders():
    n = 8
    first = [PairwiseVerdict.FIRST] * n  # system first, prefers first → system win
    second = [PairwiseVerdict.SECOND] * n  # system second, prefers second → system win
    assert win_rate_from_ordered_pairs(first, second) == pytest.approx(1.0)


def test_always_loses_both_orders():
    n = 5
    first = [PairwiseVerdict.SECOND] * n
    second = [PairwiseVerdict.FIRST] * n
    assert win_rate_from_ordered_pairs(first, second) == pytest.approx(0.0)


def test_pure_position_bias_cancels_to_half():
    """Judge always prefers the left slot → system win rate must be 0.5."""
    n = 20
    first = [PairwiseVerdict.FIRST] * n  # prefers left = system
    second = [PairwiseVerdict.FIRST] * n  # prefers left = GT
    assert win_rate_from_ordered_pairs(first, second) == pytest.approx(0.5)


def test_all_ties():
    n = 6
    ties = [PairwiseVerdict.TIE] * n
    assert win_rate_from_ordered_pairs(ties, ties) == pytest.approx(0.5)


def test_hand_averaged_mixture():
    # Item0: win then lose → 0.5; Item1: win then win → 1.0; mean = 0.75
    first = [PairwiseVerdict.FIRST, PairwiseVerdict.FIRST]
    second = [PairwiseVerdict.FIRST, PairwiseVerdict.SECOND]
    assert win_rate_from_ordered_pairs(first, second) == pytest.approx(0.75)


def test_debiased_from_points_matches_oracle():
    a = [1.0, 0.0, 0.5]
    b = [1.0, 1.0, 0.5]
    oracle = sum(0.5 * (x + y) for x, y in zip(a, b)) / 3
    assert debiased_win_rate(a, b) == pytest.approx(oracle)


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same items|lengths"):
        win_rate_from_ordered_pairs(
            [PairwiseVerdict.FIRST],
            [PairwiseVerdict.FIRST, PairwiseVerdict.SECOND],
        )


def test_empty_raises():
    with pytest.raises(ValueError, match="at least one"):
        win_rate_from_ordered_pairs([], [])
