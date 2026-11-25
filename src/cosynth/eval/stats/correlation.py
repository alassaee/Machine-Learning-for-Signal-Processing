"""Rank correlations for judge–human agreement (proposal §4 Validation)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import kendalltau, spearmanr


@dataclass(frozen=True, slots=True)
class CorrelationResult:
    coefficient: float
    pvalue: float
    n: int
    method: str


def _paired(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"length mismatch: {a.size} vs {b.size}")
    if a.size < 2:
        raise ValueError("need at least two paired observations")
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 2:
        raise ValueError("need at least two finite paired observations")
    return a, b


def spearman_rho(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> CorrelationResult:
    a, b = _paired(x, y)
    coef, p = spearmanr(a, b)
    return CorrelationResult(
        coefficient=float(coef),
        pvalue=float(p),
        n=int(a.size),
        method="spearman",
    )


def kendall_tau(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> CorrelationResult:
    a, b = _paired(x, y)
    coef, p = kendalltau(a, b)
    return CorrelationResult(
        coefficient=float(coef),
        pvalue=float(p),
        n=int(a.size),
        method="kendall",
    )
