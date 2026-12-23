"""Offline paired comparisons of two candidate selectors on fixed LAION scores."""

import numpy as np


def _array(value, name):
    if isinstance(value, np.ndarray) and not np.ma.isMaskedArray(value):
        return np.asarray(value)

    # Keep the NumPy-only path independent of PyTorch. Do not move device data.
    import torch

    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a NumPy array or CPU tensor")
    if value.device.type != "cpu":
        raise ValueError(f"{name} must be on CPU")
    if value.layout != torch.strided or value.is_quantized or value.is_complex():
        raise TypeError(f"{name} must be a dense real tensor")
    value = value.detach().resolve_neg()
    # NumPy cannot represent bfloat16 directly.
    return (value.double() if value.is_floating_point() else value).numpy()


def _indices(value, name, n, k):
    indices = _array(value, name)
    if indices.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},)")
    if indices.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integer indices")
    if np.any(indices < 0) or np.any(indices >= k):
        raise ValueError(f"{name} indices must be in [0, {k})")
    return indices.astype(np.intp, copy=False)


def _intervals(delta, hit_delta, seed, n_bootstrap):
    """Use the same resampled utterances for both contrasts in every draw."""
    rng = np.random.default_rng(seed)
    n = len(delta)
    estimates = np.empty((n_bootstrap, 2), dtype=np.float64)
    # Avoid allocating n_bootstrap x n indices for the complete evaluation.
    chunk_size = max(1, 250_000 // n)
    for start in range(0, n_bootstrap, chunk_size):
        chunk = estimates[start : start + chunk_size]
        ids = rng.integers(0, n, size=(len(chunk), n))
        chunk[:, 0] = delta[ids].mean(axis=1)
        chunk[:, 1] = hit_delta[ids].mean(axis=1)
    return np.quantile(estimates, [0.025, 0.975], axis=0).T.tolist()


def compare_selections(reference_scores, baseline, proposed, *, seed=42, n_bootstrap=10000):
    """Compare selectors on n utterances with the same k candidate clips each.

    Scores have shape (n, k). Both selections are integer vectors of shape (n,)
    with zero-based indices. Deltas are proposed minus baseline. Random is the
    expected score under uniform selection, oracle the mean per-row maximum.
    All candidates exactly tied at a row's maximum count as hits. Rates are
    fractions. Changes include gains, losses and equal-score switches (ties).

    The 95% percentile bootstrap resamples paired utterances, never candidates.
    These intervals condition on the supplied clips and fitted selectors. For a
    single utterance they necessarily collapse to the observed differences.
    """
    for name, value in (("seed", seed), ("n_bootstrap", n_bootstrap)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
    seed, n_bootstrap = int(seed), int(n_bootstrap)
    if seed < 0 or n_bootstrap < 1:
        raise ValueError("seed must be nonnegative and n_bootstrap must be positive")

    scores = _array(reference_scores, "reference_scores")
    if scores.ndim != 2 or 0 in scores.shape:
        raise ValueError("reference_scores must have non-empty shape (n, k)")
    if scores.dtype.kind not in "iuf":
        raise TypeError("reference_scores must contain real numbers")
    scores = scores.astype(np.float64, copy=False)
    if not np.isfinite(scores).all() or np.any(np.abs(scores) > 1 + 1e-6):
        raise ValueError("reference_scores must contain finite cosine scores in [-1, 1]")

    n, k = scores.shape
    baseline_indices = _indices(baseline, "baseline", n, k)
    proposed_indices = _indices(proposed, "proposed", n, k)
    changed = proposed_indices != baseline_indices
    rows = np.arange(n)
    baseline_scores = scores[rows, baseline_indices]
    proposed_scores = scores[rows, proposed_indices]
    best = scores.max(axis=1)
    baseline_hits = baseline_scores == best
    proposed_hits = proposed_scores == best
    delta = proposed_scores - baseline_scores
    hit_delta = proposed_hits.astype(np.int8) - baseline_hits.astype(np.int8)
    score_ci, rate_ci = _intervals(delta, hit_delta, seed, n_bootstrap)
    return {
        "n": n,
        "k": k,
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "baseline": float(baseline_scores.mean()),
        "proposed": float(proposed_scores.mean()),
        "random": float(scores.mean()),
        "oracle": float(best.mean()),
        "delta": float(delta.mean()),
        "delta_ci95": score_ci,
        "changes": int(np.count_nonzero(changed)),
        "gains": int(np.count_nonzero(delta > 0)),
        "losses": int(np.count_nonzero(delta < 0)),
        "ties": int(np.count_nonzero(changed & (delta == 0))),
        "baseline_best_rate": float(baseline_hits.mean()),
        "proposed_best_rate": float(proposed_hits.mean()),
        "best_rate_delta": float(hit_delta.mean()),
        "best_rate_delta_ci95": rate_ci,
    }
