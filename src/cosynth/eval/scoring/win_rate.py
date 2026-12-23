"""Position-debiased pairwise win-rate against ground truth.

Proposal §4: each judge compares the system output with the ground truth in
both presentation orders; the win-rate averages the two orderings so a pure
position bias cancels.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np


class PairwiseVerdict(str, Enum):
    """Who is preferred in a single ordered comparison (first, second, or tie)."""

    FIRST = "first"
    SECOND = "second"
    TIE = "tie"


@dataclass(frozen=True, slots=True)
class OrderedPairResult:
    """One comparison of (left, right) presented in that screen order."""

    verdict: PairwiseVerdict


def system_points(verdict: PairwiseVerdict, *, system_is_first: bool) -> float:
    """Score for the system on one ordered trial: 1 win, 0.5 tie, 0 loss."""
    if verdict is PairwiseVerdict.TIE:
        return 0.5
    system_won = (verdict is PairwiseVerdict.FIRST) == system_is_first
    return 1.0 if system_won else 0.0


def debiased_win_rate(
    points_system_first: Sequence[float] | np.ndarray,
    points_system_second: Sequence[float] | np.ndarray,
) -> float:
    """Mean of per-item averages of the two orderings.

    Each entry is already a system point in {0, 0.5, 1} for that order.
    """
    a = np.asarray(points_system_first, dtype=np.float64).reshape(-1)
    b = np.asarray(points_system_second, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(
            f"order lengths differ: system-first={a.size}, system-second={b.size}"
        )
    if a.size == 0:
        raise ValueError("need at least one paired comparison")
    for name, arr in ("system_first", a), ("system_second", b):
        if np.any((arr < 0) | (arr > 1)):
            raise ValueError(f"{name} points must lie in [0, 1]")
    per_item = 0.5 * (a + b)
    return float(per_item.mean())


def win_rate_from_ordered_pairs(
    system_first: Sequence[PairwiseVerdict | OrderedPairResult | str],
    system_second: Sequence[PairwiseVerdict | OrderedPairResult | str],
) -> float:
    """Debiased win-rate from verdicts in both presentation orders.

    Parameters
    ----------
    system_first:
        Verdicts when the system output is shown first and GT second.
    system_second:
        Verdicts when GT is shown first and the system output second.
    """
    if len(system_first) != len(system_second):
        raise ValueError("both orders must cover the same items")
    if not system_first:
        raise ValueError("need at least one paired comparison")

    pts_first = [
        system_points(_as_verdict(v), system_is_first=True) for v in system_first
    ]
    pts_second = [
        system_points(_as_verdict(v), system_is_first=False) for v in system_second
    ]
    return debiased_win_rate(pts_first, pts_second)


def _as_verdict(
    value: PairwiseVerdict | OrderedPairResult | str,
) -> PairwiseVerdict:
    if isinstance(value, OrderedPairResult):
        return value.verdict
    if isinstance(value, PairwiseVerdict):
        return value
    return PairwiseVerdict(str(value).lower())
