"""Expected G-Eval grade from token probabilities or repeated samples.

Proposal §4: use E[score] = Σ_k k p(k) when the judge exposes class
probabilities; otherwise average a fixed number of independent samples.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DEFAULT_GRADES = (1, 2, 3, 4, 5)


def expected_grade(
    probs: Sequence[float] | np.ndarray,
    grades: Sequence[int] | np.ndarray = DEFAULT_GRADES,
) -> float:
    """Return Σ_k grade_k * p_k.

    ``probs`` must be non-negative and sum to 1 (within tolerance).
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    g = np.asarray(grades, dtype=np.float64).reshape(-1)
    if p.size != g.size:
        raise ValueError(f"probs length {p.size} != grades length {g.size}")
    if p.size == 0:
        raise ValueError("probs must be non-empty")
    if np.any(p < 0):
        raise ValueError("probs must be non-negative")
    total = float(p.sum())
    if not np.isfinite(total) or abs(total - 1.0) > 1e-6:
        raise ValueError(f"probs must sum to 1.0, got {total}")
    return float(np.dot(g, p))


def expected_grade_from_logits(
    logits: Sequence[float] | np.ndarray,
    grades: Sequence[int] | np.ndarray = DEFAULT_GRADES,
) -> float:
    """Softmax logits over grade classes, then :func:`expected_grade`."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if z.size == 0:
        raise ValueError("logits must be non-empty")
    if z.size != len(grades):
        raise ValueError(f"logits length {z.size} != grades length {len(grades)}")
    z = z - np.max(z)
    exp = np.exp(z)
    probs = exp / exp.sum()
    return expected_grade(probs, grades=grades)


def mean_of_samples(
    samples: Sequence[float | int] | np.ndarray,
    *,
    n_required: int | None = 5,
    grades: Sequence[int] | np.ndarray = DEFAULT_GRADES,
) -> float:
    """Mean of discrete grade samples when the API returns no probabilities.

    If ``n_required`` is set, ``samples`` must contain exactly that many values
    (proposal default: five). Grades must lie in ``grades``.
    """
    x = np.asarray(samples, dtype=np.float64).reshape(-1)
    if x.size == 0:
        raise ValueError("samples must be non-empty")
    if n_required is not None and x.size != n_required:
        raise ValueError(f"expected {n_required} samples, got {x.size}")
    allowed = set(int(g) for g in grades)
    for value in x:
        if int(value) != value or int(value) not in allowed:
            raise ValueError(f"sample {value} not in grades {sorted(allowed)}")
    return float(x.mean())
