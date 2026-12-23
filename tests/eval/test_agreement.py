"""Oracle tests for Krippendorff's alpha with independent coincidence math."""

from __future__ import annotations

import numpy as np
import pytest

from cosynth.eval.scoring.agreement import krippendorff_alpha


def _independent_alpha_interval(data: np.ndarray) -> float:
    """Recompute interval alpha via coincidence matrix (test-side oracle)."""
    data = np.asarray(data, dtype=np.float64)
    values = data[~np.isnan(data)]
    domain = np.unique(values)
    idx = {float(v): i for i, v in enumerate(domain)}
    m = domain.size
    coinc = np.zeros((m, m))
    for col in range(data.shape[1]):
        obs = data[:, col]
        obs = obs[~np.isnan(obs)]
        n_u = obs.size
        if n_u < 2:
            continue
        for i in range(n_u):
            for j in range(n_u):
                if i == j:
                    continue
                coinc[idx[float(obs[i])], idx[float(obs[j])]] += 1.0 / (n_u - 1)
    n = coinc.sum()
    delta = (domain[:, None] - domain[None, :]) ** 2
    d_o = (coinc * delta).sum() / n
    n_c = coinc.sum(axis=1)
    outer = np.outer(n_c, n_c)
    np.fill_diagonal(outer, n_c * (n_c - 1))
    d_e = (outer * delta).sum() / (n * (n - 1))
    return float(1.0 - d_o / d_e)


def test_perfect_agreement_is_one():
    data = np.array(
        [
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5],
        ],
        dtype=float,
    )
    assert krippendorff_alpha(data, level="interval") == pytest.approx(1.0)
    assert krippendorff_alpha(data, level="nominal") == pytest.approx(1.0)
    assert krippendorff_alpha(data, level="ordinal") == pytest.approx(1.0)


def test_matches_independent_interval_oracle():
    rng = np.random.default_rng(7)
    data = rng.integers(1, 6, size=(4, 30)).astype(float)
    # Punch a few missing cells.
    data[0, 3] = np.nan
    data[2, 10] = np.nan
    got = krippendorff_alpha(data, level="interval")
    oracle = _independent_alpha_interval(data)
    assert got == pytest.approx(oracle, rel=0, abs=1e-12)


def test_known_example_matches_reference_package_values():
    """Krippendorff textbook matrix; values cross-checked against `krippendorff`.

    The independent oracle above already guards the formula. This pins the
    classic 4×12 example to the reference library's published numbers so a
    silent distance-metric regression is caught.
    """
    data = np.array(
        [
            [1, 2, 3, 3, 2, 1, 4, 1, 2, np.nan, np.nan, np.nan],
            [1, 2, 3, 3, 2, 1, 4, 1, 2, 5, np.nan, 3],
            [np.nan, 3, 3, 3, 2, 1, 4, 1, 2, 3, 5, 3],
            [1, 2, 3, 3, 2, 1, 4, 1, 2, 3, 5, 4],
        ],
        dtype=float,
    )
    # Reference: krippendorff.alpha on this matrix (nominal/ordinal/interval).
    assert krippendorff_alpha(data, level="nominal") == pytest.approx(
        0.8205128205128205, abs=1e-12
    )
    assert krippendorff_alpha(data, level="ordinal") == pytest.approx(
        0.938009470151043, abs=1e-12
    )
    assert krippendorff_alpha(data, level="interval") == pytest.approx(
        0.9035222052067381, abs=1e-12
    )


def test_interval_closed_form_on_continuous_scores_matches_oracle():
    """Expected grades are continuous: every rating is a distinct value."""
    rng = np.random.default_rng(11)
    latent = rng.normal(size=60)
    data = np.stack([latent + rng.normal(scale=s, size=60) for s in (0.3, 0.6, 1.0)])
    data[1, ::7] = np.nan
    assert krippendorff_alpha(data, level="interval") == pytest.approx(
        _independent_alpha_interval(data), abs=1e-10
    )


def test_interval_matches_reference_package_when_installed():
    krippendorff = pytest.importorskip("krippendorff")
    rng = np.random.default_rng(5)
    data = rng.normal(size=(3, 200)) + rng.normal(size=200)
    data[0, :20] = np.nan
    expected = krippendorff.alpha(reliability_data=data, level_of_measurement="interval")
    assert krippendorff_alpha(data, level="interval") == pytest.approx(expected, abs=1e-10)


def test_independent_judges_give_alpha_near_zero():
    rng = np.random.default_rng(3)
    data = rng.normal(size=(3, 5000))
    assert abs(krippendorff_alpha(data, level="interval")) < 0.03


def test_constant_all_same_value_is_one_or_undefined_safe():
    data = np.full((3, 10), 4.0)
    assert krippendorff_alpha(data, level="interval") == pytest.approx(1.0)


def test_requires_two_coders():
    with pytest.raises(ValueError, match="two coders"):
        krippendorff_alpha([[1, 2, 3]], level="interval")
