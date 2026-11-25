"""Nonparametric bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    estimate: float
    low: float
    high: float
    n_bootstrap: int
    level: float
    statistic_name: str


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    statistic: Callable[[np.ndarray], float] | None = None,
    n_bootstrap: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
    statistic_name: str | None = None,
) -> BootstrapCI:
    """Percentile bootstrap CI for ``statistic(values)`` (default: mean)."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 0:
        raise ValueError("values must be non-empty")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")

    if statistic is None:
        stat_fn: Callable[[np.ndarray], float] = lambda arr: float(np.mean(arr))
        name = statistic_name or "mean"
    else:
        stat_fn = statistic
        name = statistic_name or getattr(statistic, "__name__", "statistic")

    estimate = float(stat_fn(x))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_bootstrap, dtype=np.float64)
    n = x.size
    for i in range(n_bootstrap):
        sample = x[rng.integers(0, n, size=n)]
        boots[i] = float(stat_fn(sample))

    alpha = 1.0 - level
    low, high = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(
        estimate=estimate,
        low=float(low),
        high=float(high),
        n_bootstrap=n_bootstrap,
        level=level,
        statistic_name=name,
    )
