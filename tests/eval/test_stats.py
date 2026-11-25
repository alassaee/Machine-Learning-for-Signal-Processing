"""Oracle tests for bootstrap CIs, Holm correction, and rank correlations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kendalltau, spearmanr, wilcoxon

from cosynth.eval.stats.bootstrap import bootstrap_ci
from cosynth.eval.stats.correlation import kendall_tau, spearman_rho
from cosynth.eval.stats.wilcoxon_holm import holm_correct, paired_wilcoxon_holm


def test_bootstrap_mean_contains_sample_mean_and_is_reproducible():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=2.0, scale=1.0, size=80)
    ci = bootstrap_ci(x, n_bootstrap=5_000, seed=123, level=0.95)
    assert ci.low <= ci.estimate <= ci.high
    assert ci.estimate == pytest.approx(float(np.mean(x)))
    ci2 = bootstrap_ci(x, n_bootstrap=5_000, seed=123, level=0.95)
    assert (ci.low, ci.high) == (ci2.low, ci2.high)


def test_bootstrap_width_shrinks_with_n():
    rng = np.random.default_rng(1)
    small = rng.normal(size=20)
    large = np.concatenate([small, rng.normal(size=180)])
    ci_s = bootstrap_ci(small, n_bootstrap=4_000, seed=0)
    ci_l = bootstrap_ci(large, n_bootstrap=4_000, seed=0)
    assert (ci_l.high - ci_l.low) < (ci_s.high - ci_s.low)


def test_bootstrap_coverage_on_gaussian_mean():
    """Rough frequentist check: ~95% of CIs should cover the true mean.

    This is a property test against a known generative process, not against the
    implementation's own formula.
    """
    true_mean = 0.0
    rng = np.random.default_rng(42)
    covered = 0
    trials = 80
    for t in range(trials):
        x = rng.normal(loc=true_mean, scale=1.0, size=40)
        ci = bootstrap_ci(x, n_bootstrap=1_500, seed=t, level=0.95)
        covered += int(ci.low <= true_mean <= ci.high)
    rate = covered / trials
    # Loose band: binomial noise around 0.95 with n=80.
    assert 0.80 <= rate <= 1.0


def test_holm_hand_example():
    # Classic: p = [0.01, 0.04, 0.03], alpha=0.05, m=3
    # Sorted: 0.01, 0.03, 0.04
    # Compare to alpha/(m-k+1): 0.05/3, 0.05/2, 0.05/1 → reject, reject, reject?
    # Adjusted: max of (3*0.01=0.03, 2*0.03=0.06, 1*0.04=0.04) with monotonicity
    # sorted adj: 0.03, max(0.03,0.06)=0.06, max(0.06,0.04)=0.06
    # so adjusted in original order: 0.03, 0.06, 0.06
    p = np.array([0.01, 0.04, 0.03])
    adj, reject = holm_correct(p, alpha=0.05)
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06], atol=1e-12)
    assert list(reject) == [True, False, False]


def test_holm_monotone_in_sorted_order():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, size=15)
    adj, _ = holm_correct(p, alpha=0.05)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-15)


def test_paired_wilcoxon_matches_scipy_and_holm():
    rng = np.random.default_rng(3)
    a = rng.normal(size=40)
    b = a - 0.4  # systematic shift → should be significant
    c = a + rng.normal(scale=0.01, size=40)  # near-identical → not significant

    res_ab = wilcoxon(a, b)
    out = paired_wilcoxon_holm(
        [("a_vs_b", a, b), ("a_vs_c", a, c)],
        alpha=0.05,
    )
    assert out[0].pvalue == pytest.approx(float(res_ab.pvalue))
    assert out[0].reject_holm is True
    # Near-null contrast should have larger raw p than the shifted one.
    assert out[1].pvalue > out[0].pvalue


def test_all_zero_differences_give_p_one():
    x = np.arange(10.0)
    out = paired_wilcoxon_holm([("same", x, x)])
    assert out[0].pvalue == pytest.approx(1.0)
    assert out[0].reject_holm is False


def test_spearman_and_kendall_match_scipy():
    rng = np.random.default_rng(4)
    x = rng.normal(size=50)
    y = 0.7 * x + rng.normal(scale=0.3, size=50)
    sp = spearman_rho(x, y)
    kd = kendall_tau(x, y)
    sp_ref = spearmanr(x, y)
    kd_ref = kendalltau(x, y)
    assert sp.coefficient == pytest.approx(float(sp_ref.correlation))
    assert sp.pvalue == pytest.approx(float(sp_ref.pvalue))
    assert kd.coefficient == pytest.approx(float(kd_ref.correlation))
    assert kd.pvalue == pytest.approx(float(kd_ref.pvalue))


def test_perfect_rank_correlation_is_one():
    x = np.arange(20.0)
    y = 2.0 * x + 3.0
    assert spearman_rho(x, y).coefficient == pytest.approx(1.0)
    assert kendall_tau(x, y).coefficient == pytest.approx(1.0)


def test_correlation_length_mismatch():
    with pytest.raises(ValueError, match="length"):
        spearman_rho([1, 2, 3], [1, 2])
