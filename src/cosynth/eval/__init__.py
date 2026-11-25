"""Evaluation redesign: judges, panel aggregation, and statistics."""

from cosynth.eval.scoring.agreement import krippendorff_alpha
from cosynth.eval.scoring.expected_grade import (
    expected_grade,
    expected_grade_from_logits,
    mean_of_samples,
)
from cosynth.eval.scoring.panel import (
    aggregate_panel,
    leave_one_judge_out,
    ranking_from_scores,
    z_normalize,
)
from cosynth.eval.scoring.win_rate import (
    PairwiseVerdict,
    debiased_win_rate,
    win_rate_from_ordered_pairs,
)
from cosynth.eval.stats.bootstrap import bootstrap_ci
from cosynth.eval.stats.correlation import kendall_tau, spearman_rho
from cosynth.eval.stats.wilcoxon_holm import holm_correct, paired_wilcoxon_holm

__all__ = [
    "PairwiseVerdict",
    "aggregate_panel",
    "bootstrap_ci",
    "debiased_win_rate",
    "expected_grade",
    "expected_grade_from_logits",
    "holm_correct",
    "kendall_tau",
    "krippendorff_alpha",
    "leave_one_judge_out",
    "mean_of_samples",
    "paired_wilcoxon_holm",
    "ranking_from_scores",
    "spearman_rho",
    "win_rate_from_ordered_pairs",
    "z_normalize",
]
