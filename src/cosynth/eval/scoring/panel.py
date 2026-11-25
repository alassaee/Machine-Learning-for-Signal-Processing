"""Multi-judge panel aggregation with per-judge z-normalization.

Proposal §4: z-normalize each judge's scores before averaging, and check whether
system rankings survive leave-one-judge-out.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def z_normalize(
    scores: np.ndarray | list[float],
    *,
    ddof: int = 0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return (x - mean) / std over the last axis values flattened as a vector.

    Constant vectors become all zeros (std treated as 0).
    """
    x = np.asarray(scores, dtype=np.float64)
    if x.size == 0:
        raise ValueError("scores must be non-empty")
    flat = x.reshape(-1)
    mean = flat.mean()
    std = flat.std(ddof=ddof)
    if std < eps:
        return np.zeros_like(x, dtype=np.float64)
    return (x - mean) / std


def aggregate_panel(
    judge_scores: Mapping[str, np.ndarray | list[float]],
    *,
    ddof: int = 0,
) -> dict[str, np.ndarray]:
    """Z-normalize each judge, then average across judges.

    Parameters
    ----------
    judge_scores:
        Mapping judge_id -> 1-D array of per-item (or per-system) scores.
        All judges must share the same length.

    Returns
    -------
    dict with keys:
        ``per_judge_z``: dict[str, ndarray]
        ``panel``: ndarray of mean z-scores
        ``judge_ids``: tuple of judge ids in iteration order
    """
    if not judge_scores:
        raise ValueError("judge_scores must be non-empty")
    ids = tuple(judge_scores.keys())
    arrays = [np.asarray(judge_scores[j], dtype=np.float64).reshape(-1) for j in ids]
    n = arrays[0].size
    if n == 0:
        raise ValueError("each judge must provide at least one score")
    for j, arr in zip(ids, arrays):
        if arr.size != n:
            raise ValueError(f"judge {j!r} has length {arr.size}, expected {n}")
    per_judge_z = {j: z_normalize(arr, ddof=ddof) for j, arr in zip(ids, arrays)}
    stacked = np.stack([per_judge_z[j] for j in ids], axis=0)
    panel = stacked.mean(axis=0)
    return {"per_judge_z": per_judge_z, "panel": panel, "judge_ids": ids}


def leave_one_judge_out(
    judge_scores: Mapping[str, np.ndarray | list[float]],
    *,
    ddof: int = 0,
) -> dict[str, np.ndarray]:
    """Panel means when each judge is removed in turn.

    Returns mapping ``left_out_judge_id -> panel_without_that_judge``.
    """
    if len(judge_scores) < 2:
        raise ValueError("leave-one-out requires at least two judges")
    ids = tuple(judge_scores.keys())
    out: dict[str, np.ndarray] = {}
    for left_out in ids:
        remaining = {j: judge_scores[j] for j in ids if j != left_out}
        out[left_out] = aggregate_panel(remaining, ddof=ddof)["panel"]
    return out


def ranking_from_scores(scores: np.ndarray | list[float]) -> tuple[int, ...]:
    """Argsort descending (higher score = better rank). Ties keep stable order."""
    x = np.asarray(scores, dtype=np.float64).reshape(-1)
    return tuple(int(i) for i in np.argsort(-x, kind="mergesort"))
