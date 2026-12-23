"""Krippendorff's alpha for multi-judge reliability.

Implements the coincidence-matrix form (Krippendorff, Content Analysis, 4th ed.)
for nominal, ordinal, and interval levels. Missing ratings are NaN.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Level = str  # "nominal" | "ordinal" | "interval"


def krippendorff_alpha(
    reliability_data: np.ndarray | Sequence[Sequence[float | None]],
    *,
    level: Level = "interval",
) -> float:
    """Compute Krippendorff's alpha.

    Parameters
    ----------
    reliability_data:
        Array shaped (n_coders, n_items). Use ``np.nan`` / ``None`` for missing.
    level:
        ``nominal``, ``ordinal``, or ``interval`` distance metric.
    """
    data = _as_float_array(reliability_data)
    if data.ndim != 2:
        raise ValueError("reliability_data must be 2-D (coders x items)")
    if data.shape[0] < 2:
        raise ValueError("need at least two coders")
    if data.shape[1] < 1:
        raise ValueError("need at least one item")
    if level not in {"nominal", "ordinal", "interval"}:
        raise ValueError(f"unsupported level: {level!r}")

    values = data[~np.isnan(data)]
    if values.size == 0:
        raise ValueError("no observed ratings")
    if level == "interval":
        return _interval_alpha(data)
    return _coincidence_alpha(data, level=level)


def _interval_alpha(data: np.ndarray) -> float:
    """Closed form for the squared-difference metric; O(coders x items) memory.

    Continuous scores (expected grades, z-scores) have as many distinct values as
    ratings, which makes the coincidence matrix quadratic in the number of items.
    """
    observed = ~np.isnan(data)
    m_u = observed.sum(axis=0)
    pairable = m_u >= 2
    if not np.any(pairable):
        raise ValueError("not enough paired ratings to compute alpha")
    x = np.where(observed, data, 0.0)[:, pairable]
    m = m_u[pairable].astype(np.float64)
    n = float(m.sum())
    if n <= 1:
        raise ValueError("not enough paired ratings to compute alpha")
    s1 = x.sum(axis=0)
    s2 = (x * x).sum(axis=0)
    # Σ_{i≠j} (v_i - v_j)^2 = 2 (m Σv² - (Σv)²) within a unit.
    d_o = float((2.0 * (m * s2 - s1 * s1) / (m - 1.0)).sum() / n)
    total, total_sq = float(s1.sum()), float(s2.sum())
    d_e = 2.0 * (n * total_sq - total * total) / (n * (n - 1.0))
    if d_e <= 1e-15 * max(1.0, total_sq):
        return 1.0 if d_o <= 1e-15 * max(1.0, total_sq) else float("nan")
    return float(1.0 - d_o / d_e)


def _coincidence_alpha(data: np.ndarray, *, level: Level) -> float:
    values = data[~np.isnan(data)]
    domain = np.unique(values)
    value_to_idx = {float(v): i for i, v in enumerate(domain)}
    m = domain.size

    coincidence = np.zeros((m, m), dtype=np.float64)
    for col in range(data.shape[1]):
        observed = data[:, col]
        observed = observed[~np.isnan(observed)]
        n_u = observed.size
        if n_u < 2:
            continue
        for i in range(n_u):
            for j in range(n_u):
                if i == j:
                    continue
                r = value_to_idx[float(observed[i])]
                c = value_to_idx[float(observed[j])]
                coincidence[r, c] += 1.0 / (n_u - 1)

    n = coincidence.sum()
    if n <= 1:
        raise ValueError("not enough paired ratings to compute alpha")

    n_c = coincidence.sum(axis=1)
    delta = _distance_matrix(domain, level=level, n_c=n_c)

    d_o = float((coincidence * delta).sum() / n)
    # Expected disagreement uses n_c n_k over all cells (δ_cc = 0 on diagonal).
    d_e = float((np.outer(n_c, n_c) * delta).sum() / (n * (n - 1)))

    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else float("nan")
    return float(1.0 - (d_o / d_e))


def _as_float_array(
    reliability_data: np.ndarray | Sequence[Sequence[float | None]],
) -> np.ndarray:
    if isinstance(reliability_data, np.ndarray):
        return np.array(reliability_data, dtype=np.float64, copy=True)
    rows = []
    for row in reliability_data:
        rows.append([np.nan if v is None else float(v) for v in row])
    return np.asarray(rows, dtype=np.float64)


def _distance_matrix(
    domain: np.ndarray,
    *,
    level: Level,
    n_c: np.ndarray,
) -> np.ndarray:
    m = domain.size
    delta = np.zeros((m, m), dtype=np.float64)
    if level == "nominal":
        for i in range(m):
            for j in range(m):
                delta[i, j] = 0.0 if i == j else 1.0
        return delta
    if level == "interval":
        for i in range(m):
            for j in range(m):
                delta[i, j] = (domain[i] - domain[j]) ** 2
        return delta
    # Ordinal: frequency-weighted midrank distance (Krippendorff).
    # δ(i,j) = (Σ_{g=i..j} n_g - (n_i + n_j)/2)^2
    for i in range(m):
        for j in range(m):
            lo, hi = (i, j) if i <= j else (j, i)
            span = float(n_c[lo : hi + 1].sum()) - 0.5 * float(n_c[i] + n_c[j])
            delta[i, j] = span**2
    return delta
