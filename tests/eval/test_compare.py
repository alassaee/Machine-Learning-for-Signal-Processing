"""Eval-paper vs Eval-new comparison helpers."""

from __future__ import annotations

import pytest

from cosynth.eval.compare import anchor_agreement, compare_systems, panel_columns


def _record(sample, criterion, text, expected, judge="qwen3_omni", system="sys"):
    return {
        "kind": "pointwise",
        "judge_id": judge,
        "system_id": system,
        "sample_id": sample,
        "criterion": criterion,
        "text_score": text,
        "score": expected,
        "status": "scored",
    }


def test_anchor_agreement_exact_and_partial():
    paper = {"a": {"sp": 4}, "b": {"sp": 2}, "c": {"sp": 5}, "d": {"sp": 3}, "e": {"sp": None}}
    records = [
        _record("a", "sp", 4, 3.9),
        _record("b", "sp", 2, 2.2),
        _record("c", "sp", 5, 4.7),
        _record("d", "sp", 4, 3.6),
        _record("e", "sp", 3, 3.0),
        _record("a", "sp", 1, 1.0, judge="gemini"),  # other judges are ignored
    ]
    out = anchor_agreement(paper, records, judge_id="qwen3_omni", system_id="sys")["sp"]
    assert out["n"] == 4
    assert out["exact_match_rate"] == pytest.approx(0.75)
    assert out["mean_abs_diff_text"] == pytest.approx(0.25)
    assert out["spearman_expected"]["coefficient"] == pytest.approx(1.0)


def test_compare_systems_orients_lower_is_better():
    columns = {
        "paper.geval": {"s1": 4.0, "s2": 3.0, "s3": 2.0, "s4": 1.0},
        "paper.fad": {"s1": 1.0, "s2": 2.0, "s3": 3.0, "s4": 4.0},  # lower is better, same order
        "new.panel_z": {"s1": -0.1, "s2": 0.3, "s3": -0.5, "s4": -0.9},
    }
    result = compare_systems(columns, higher_is_better={"paper.fad": False})
    assert result["rankings"]["paper.fad"] == ["s1", "s2", "s3", "s4"]
    assert result["kendall_tau"]["paper.geval"]["paper.fad"]["coefficient"] == pytest.approx(1.0)
    # One adjacent swap among 4 systems: τ = (5 - 1) / 6.
    assert result["kendall_tau"]["paper.geval"]["new.panel_z"]["coefficient"] == pytest.approx(4 / 6)
    assert result["table"]["s2"]["paper.fad"] == 2.0


def test_compare_needs_three_systems_for_tau():
    result = compare_systems({"x": {"a": 1, "b": 2}, "y": {"a": 2, "b": 1}}, higher_is_better={})
    assert result["kendall_tau"]["x"]["y"] is None


def test_panel_columns_flatten_summary():
    summary = {
        "overall": {
            "panel": {"per_system": {"a": {"mean": 0.5}, "b": {"mean": -0.5}}},
            "per_judge": {"qwen3_omni": {"per_system": {"a": {"mean": 4.1}, "b": None}}},
            "pairwise_panel": None,
        }
    }
    assert panel_columns(summary) == {"new.panel_z": {"a": 0.5, "b": -0.5}, "new.qwen3_omni": {"a": 4.1}}
