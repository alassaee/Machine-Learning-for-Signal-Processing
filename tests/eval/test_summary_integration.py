"""End-to-end statistics and anonymous-listening joins without models or network."""

import json
import runpy
import sys

import numpy as np
import pytest

from cosynth.eval.judges.summary import summarize_panel
from cosynth.eval.metrics.wer import native_wer
from tests.eval.conftest import REPO_ROOT


def point(system, sample, value, *, criterion="scenario_plausibility", judge="j", **changes):
    return {
        "kind": "pointwise",
        "judge_id": judge,
        "judge_family": "synthetic",
        "judge_model": "m",
        "direction": "s2a",
        "system_id": system,
        "sample_id": sample,
        "criterion": criterion,
        "system_first": None,
        "status": "scored",
        "score": value,
        **changes,
    }


def test_paired_bootstrap_joins_on_sample_and_corrects_all_contrasts():
    rows = []
    for c in ("a", "b"):
        rows.extend(point("first", i, 4, criterion=c) for i in range(8))
        rows.extend(point("other", i, 2, criterion=c) for i in reversed(range(1, 9)))
        rows.append(point("other", 0, None, criterion=c, status="failed"))
    report = summarize_panel(rows, n_bootstrap=30)
    assert report["coverage"]["pointwise"]["j"]["failed"] == 2
    comparisons = report["paired_comparisons"]
    assert comparisons["family_size"] == 3
    assert [r["criterion"] for r in comparisons["contrasts"]] == ["a", "b", None]
    for row in comparisons["contrasts"]:
        assert row["n"] == 7
        assert row["mean_diff"] == row["ci_low"] == row["ci_high"] == 2.0
        assert row["pvalue_holm"] == pytest.approx(min(1.0, 3 * row["pvalue"]))


def test_weighted_overall_requires_complete_cases_and_uses_weights_for_both_kinds():
    rows = []
    for criterion, score, outcome in [("a", 5, True), ("b", 1, False)]:
        rows.append(point("ours", 1, score, criterion=criterion))
        rows.append(point("reference", 1, 3, criterion=criterion))
        for first in [True, False]:
            rows.append(
                point(
                    "ours",
                    1,
                    None,
                    criterion=criterion,
                    kind="pairwise",
                    verdict="first" if first == outcome else "second",
                    system_first=first,
                )
            )
    rows.append(point("ours", 2, 1, criterion="a"))
    report = summarize_panel(rows, n_bootstrap=10, reference_system="reference", weights={"a": 3, "b": 1})
    assert report["weights"] == {"a": 0.75, "b": 0.25}
    assert report["overall"]["pairwise_panel"]["per_system"]["ours"]["mean"] == 0.75
    assert report["overall"]["per_judge"]["j"]["per_system"]["ours"]["mean"] == 4
    assert report["overall"]["panel"]["per_system"]["ours"]["n"] == 1
    assert report["paired_comparisons"]["family_size"] == 0
    assert report["paired_comparisons"]["contrasts"][0]["pvalue"] is None
    for invalid in ({"a": 1}, {"a": -1, "b": 1}, {"a": 2, "b": np.nan}):
        with pytest.raises(ValueError, match="weights"):
            summarize_panel(rows, weights=invalid)


def test_empty_constant_and_failed_records_produce_finite_json():
    assert summarize_panel([])["overall"]["panel"] is None
    rows = [point(s, i, 3, judge=j) for s in ("a", "b") for i in range(3) for j in ("x", "y")]
    report = summarize_panel(rows, retest_records=rows, n_bootstrap=5)
    assert report["per_criterion"]["scenario_plausibility"]["agreement"]["alpha_interval_raw"] is None
    assert report["test_retest"]["pointwise"][0]["stats"]["spearman"] is None
    assert report["paired_comparisons"]["contrasts"][0]["pvalue"] == 1
    json.dumps(report, allow_nan=False)

    rows = [
        point("a", 0, np.nan),
        point("a", 1, None),
        point("a", 0, None, kind="pairwise", system_first=False),
        point("a", 2, None, status="abstained"),
    ]
    report = summarize_panel(rows)
    assert report["overall"]["panel"] is None
    assert report["coverage"]["pointwise"]["j"] == {
        "recorded": 3,
        "scored": 0,
        "failed": 2,
        "abstained": 1,
        "missing": 0,
    }
    assert report["coverage"]["pairwise"]["j"]["failed"] == 1
    json.dumps(report, allow_nan=False)


def test_retest_is_separate_per_judge_and_system_with_matched_inputs_only():
    first = [point("a", 1, 4), point("a", 2, 2), point("a", 3, 1), point("b", 1, 1)]
    second = [point("a", 2, 1), point("a", 1, 3), point("a", 3, None, status="failed"), point("b", 1, 2)]
    result = summarize_panel(first, retest_records=second, n_bootstrap=5)["test_retest"]
    assert result["coverage"]["pointwise"]["j"]["failed"] == 1
    a, b = result["pointwise"]
    assert a["stats"]["n"] == 2
    assert a["stats"]["mean_diff"] == 1
    assert b["stats"] is None and b["n_matched"] == 1
    with pytest.raises(ValueError, match="changed model or prompt"):
        summarize_panel(first, retest_records=[point("a", 2, 1, judge_model="other")], n_bootstrap=5)
    with pytest.raises(ValueError, match="direction"):
        summarize_panel(first, retest_records=[point("a", 2, 1, direction="a2s")], n_bootstrap=5)


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_wer_uses_only_chosen_transcripts_on_matched_subset(tmp_path):
    path = tmp_path / "manifest.jsonl"
    rows = [
        {
            "sample_id": "a",
            "model_extra": {
                "chosen": 1,
                "texts": ["ignore", "Hello, world!"],
                "transcripts": ["ignore", "hello"],
            },
        },
        {"sample_id": "b", "model_extra": {"chosen": 0, "texts": ["test"], "transcripts": [""]}},
        {"sample_id": "c", "model_extra": {"chosen": 0, "texts": ["outside"], "transcripts": ["outside"]}},
        {"sample_id": "d", "source": {"speech_text": "must never be used"}},
    ]
    jsonl(path, rows)
    assert native_wer(path, ["a", "b", "d"]) == {
        "wer": 2 / 3,
        "errors": 2,
        "reference_words": 3,
        "n": 2,
        "missing": 1,
    }
    assert native_wer(path, ["d"]) is None


def test_compare_humans_cli_joins_by_id_and_direction_without_exposing_listener_codes(
    tmp_path, monkeypatch, capsys
):
    model = [point("regression", f"x{i}", i, criterion="contextual_acoustic_fit") for i in range(1, 5)]
    model += [point("ground_truth", "x1", 3, criterion="contextual_acoustic_fit")]
    for row in model:
        row["judge_family"] = "mock"
    jsonl(tmp_path / "judgments.jsonl", model)
    manifest = tmp_path / "manifest.jsonl"
    jsonl(manifest, [{"study": "study1"}])
    plan = {"mode": "judges", "systems": {"regression": str(manifest)}}
    (tmp_path / "run.json").write_text(json.dumps(plan), encoding="utf-8")
    report_path = tmp_path / "summary.json"
    summary = summarize_panel(model, n_bootstrap=5)
    summary["run_counts"] = {"initial": {"expected": len(model), "complete": True}}
    report_path.write_text(json.dumps(summary), encoding="utf-8")
    ratings = [
        {
            "sample_id": f"x{i}",
            "direction": "s2a",
            "rater": code,
            "system": "ours",
            "scores": {"acoustic_fit": i},
            "overall": 100 - i * 10,
        }
        for i in (3, 2, 1)
        for code in ("0123", "4872")
    ]
    ratings += [
        ratings[0],
        {**ratings[1], "direction": "a2s", "rater": "9999"},
        {**ratings[2], "system": "paper_direct"},
        {**ratings[-1], "system": "reference"},
    ]
    ratings = [dict(r, study="study1") for r in ratings]
    ratings.append(dict(ratings[0], rater="old", study="study2"))
    jsonl(tmp_path / "ratings.jsonl", ratings)
    script = str(REPO_ROOT / "scripts" / "compare_humans.py")
    monkeypatch.setattr(sys, "path", list(sys.path))
    main = runpy.run_path(script)["main"]
    command = [script, "--out", str(tmp_path), "--ratings", str(tmp_path / "ratings.jsonl")]
    monkeypatch.setattr(sys, "argv", command)

    def rejected(reason):
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2 and reason in capsys.readouterr().err

    rejected("no generated clips matched")
    command.extend(["--system", "ours=regression"])
    report_path.write_text(json.dumps(dict(summary, mode="synthetic")), encoding="utf-8")
    rejected("synthetic")
    report_path.write_text(
        json.dumps(dict(summary, run_counts={"initial": {"complete": False}})), encoding="utf-8"
    )
    rejected("incomplete")
    report_path.write_text(json.dumps(summary), encoding="utf-8")
    changed = dict(plan, manifest_sha256={"regression": "wrong"})
    (tmp_path / "run.json").write_text(json.dumps(changed), encoding="utf-8")
    rejected("manifest changed")
    (tmp_path / "run.json").write_text(json.dumps(plan), encoding="utf-8")
    jsonl(manifest, [{"study": "other"}])
    rejected("no ratings match the study")
    jsonl(manifest, [{"study": "study1"}, {"study": "study2"}])
    rejected("inconsistent study IDs")
    jsonl(manifest, [{"study": "study1"}])
    main()
    text = (tmp_path / "human_agreement.json").read_text(encoding="utf-8")
    assert "0123" not in text and "4872" not in text
    report = json.loads(text)
    assert report["study"] == "study1" and report["study_verified"]
    assert report["excluded_other_studies"] == 1
    assert report["n_listeners"] == 2
    assert report["n_inputs"] == 3
    assert report["n_ratings"] == 7
    assert report["unmatched_ratings_by_listening_system"] == {"paper_direct": 1}
    assert report["system_map"]["reference"] == "ground_truth"
    assert report["overall"]["panel_per_system"]["regression"]["spearman"] == pytest.approx(-1)
    block = report["per_criterion"]["contextual_acoustic_fit"]
    assert block["panel_per_system"]["regression"]["kendall"] == pytest.approx(1)
    assert block["panel_per_system"]["ground_truth"]["kendall"] is None
