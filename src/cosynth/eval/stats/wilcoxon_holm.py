"""Paired Wilcoxon tests with Holm family-wise error correction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon


@dataclass(frozen=True, slots=True)
class WilcoxonResult:
    label: str
    statistic: float
    pvalue: float
    pvalue_holm: float
    reject_holm: bool
    n: int


def holm_correct(
    pvalues: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Holm–Bonferroni adjusted p-values and reject flags.

    Returns ``(adjusted_p, reject)`` aligned with the input order.
    """
    p = np.asarray(pvalues, dtype=np.float64).reshape(-1)
    if p.size == 0:
        raise ValueError("pvalues must be non-empty")
    if np.any((p < 0) | (p > 1) | ~np.isfinite(p)):
        raise ValueError("pvalues must be finite and in [0, 1]")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")

    m = p.size
    order = np.argsort(p, kind="mergesort")
    adjusted = np.empty(m, dtype=np.float64)
    # Step-up: adj[i] = max_{j<=i} min(1, (m-j)*p_(j)) in sorted space.
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * p[idx]
        running = max(running, candidate)
        adjusted[idx] = min(1.0, running)

    # Enforce monotonicity in sorted order (non-decreasing adjusted p).
    sorted_adj = adjusted[order].copy()
    for i in range(1, m):
        sorted_adj[i] = max(sorted_adj[i], sorted_adj[i - 1])
    adjusted[order] = np.minimum(sorted_adj, 1.0)

    reject = adjusted < alpha
    return adjusted, reject


def paired_wilcoxon_holm(
    pairs: Sequence[tuple[str, Sequence[float], Sequence[float]]],
    *,
    alpha: float = 0.05,
    zero_method: str = "wilcox",
    alternative: str = "two-sided",
) -> list[WilcoxonResult]:
    """Run paired Wilcoxon tests on several system contrasts, then Holm-correct.

    Parameters
    ----------
    pairs:
        Sequence of ``(label, scores_a, scores_b)`` with equal-length paired
        per-item scores.
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")

    raw: list[tuple[str, float, float, int]] = []
    for label, a_raw, b_raw in pairs:
        a = np.asarray(a_raw, dtype=np.float64).reshape(-1)
        b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
        if a.size != b.size:
            raise ValueError(f"{label}: paired lengths {a.size} vs {b.size}")
        if a.size < 1:
            raise ValueError(f"{label}: empty paired sample")
        diff = a - b
        if np.allclose(diff, 0.0):
            # scipy raises on all-zero differences; treat as p=1.
            raw.append((label, 0.0, 1.0, int(a.size)))
            continue
        res = wilcoxon(a, b, zero_method=zero_method, alternative=alternative)
        raw.append((label, float(res.statistic), float(res.pvalue), int(a.size)))

    adjusted, reject = holm_correct([p for _, _, p, _ in raw], alpha=alpha)
    return [
        WilcoxonResult(
            label=label,
            statistic=stat,
            pvalue=p,
            pvalue_holm=float(adjusted[i]),
            reject_holm=bool(reject[i]),
            n=n,
        )
        for i, (label, stat, p, n) in enumerate(raw)
    ]
