"""Synthetic checks of the blind context-shift diagnostics."""

import json
import runpy
import sys

import pytest

from tests.eval.conftest import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts/check_local_judges.py"


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--out", str(tmp_path)])
    commands = runpy.run_path(str(SCRIPT))
    for direction in ("a2s", "s2a"):
        folder = tmp_path / direction
        folder.mkdir()
        sizes = {"ground_truth": 3, "private_submission": 3}
        criteria = ["scenario_plausibility", "controlled_detail"]
        plan = {
            "direction": direction,
            "criteria": criteria,
            "items_per_system": sizes,
            "pointwise_requests_per_judge": 12,
            "pairwise_requests_per_judge": 0,
            "judges": {"j1": {}, "j2": {}},
        }
        (folder / "run.json").write_text(json.dumps(plan), encoding="utf-8")
        rows, controls = [], []
        for judge in plan["judges"]:
            for system in sizes:
                for criterion in criteria:
                    for i in range(3):
                        score = i + 2 if judge == "j1" else 4 - i
                        row = dict(
                            direction=direction,
                            kind="pointwise",
                            judge_id=judge,
                            judge_family="synthetic",
                            judge_model=judge,
                            system_id=system,
                            sample_id=f"secret{i}",
                            criterion=criterion,
                            status="scored",
                            score=score,
                            text_score=3 if i == 0 else score,
                        )
                        rows.append(row)
                        if system == "ground_truth" and criterion == "scenario_plausibility":
                            controls.append(dict(row, score=[1, 3, 5][i]))
        write_rows(folder / "judgments.jsonl", [dict(rows[0], status="failed"), *rows])
        write_rows(folder / "control.jsonl", reversed(controls))
    return commands


def test_cli_no_ranking_and_correct_pairing(pilot, tmp_path):
    pilot["main"]()
    text = (tmp_path / "diagnostics.json").read_text(encoding="utf-8")
    assert not any(s in text for s in ("private_submission", "ground_truth", "secret", "ranking"))
    result = json.loads(text)
    assert result["synthetic"] is True
    assert result["a2s"]["n_regular"] == 24
    assert result["global"]["n_controls"] == 12
    stats = result["global"]["per_judge"]["j1"]
    assert stats["all"]["n"] == 30
    assert stats["regular"]["modal_percent"] == pytest.approx(200 / 3)
    assert stats["regular"]["modal_grades"] == [3]
    assert stats["regular"]["score_sd"] == pytest.approx((2 / 3) ** 0.5)
    assert stats["sensitivity"]["n"] == 6
    assert (
        stats["sensitivity"]["ties"]
        == stats["sensitivity"]["positive"]
        == stats["sensitivity"]["negative"]
        == 2
    )
    assert stats["sensitivity"]["pair_accuracy"] == 0.5
    agreement = result["global"]["agreement"]["scenario_plausibility"][0]
    assert agreement["n"] == 12 and agreement["spearman"] == pytest.approx(-1)


def test_retest_requires_identical_prompts_and_uses_raw_grades(pilot):
    base = dict(
        kind="pointwise",
        direction="s2a",
        judge_id="local",
        judge_family="model",
        judge_model="test",
        criterion="scenario_plausibility",
        method="expected_grade",
        status="scored",
        system_id="sys",
        prompt_sha256="abc",
        score=3.0,
    )
    a, b = dict(base, sample_id="one"), dict(base, sample_id="two")
    compare = pilot["repeatability"]
    assert compare([a, b], [dict(b, score=3.5), a])["local"] == {
        "n": 2,
        "mean_absolute_difference": 0.25,
        "max_absolute_difference": 0.5,
        "exact_matches": 1,
    }
    with pytest.raises(ValueError, match="Unpaired"):
        compare([a, b], [a, a])
    with pytest.raises(ValueError, match="Different"):
        compare([a, b], [a, dict(b, prompt_sha256="changed")])


def test_independent_validation_study(pilot, tmp_path):
    plan = tmp_path / "s2a" / "run.json"
    plan.write_text(json.dumps({**json.loads(plan.read_text()), "study": "validation"}))
    with pytest.raises(ValueError, match="different studies"):
        pilot["report"](tmp_path)
    stats = pilot["report"](tmp_path, "s2a")
    assert "a2s" not in stats and stats["global"]["n_regular"] == 24


def test_abstentions_and_constants(pilot, tmp_path):
    path = tmp_path / "a2s" / "judgments.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["judge_id"] == "j1":
            row.update(score=3, text_score=None)
    rows[-1].update(status="abstained", score=None)
    write_rows(path, rows)
    report = pilot["report"](tmp_path)["a2s"]
    assert report["agreement"]["controlled_detail"][0] == {"judges": ["j1", "j2"], "n": 5, "spearman": None}
    assert report["per_judge"]["j1"]["regular"]["modal_percent"] is None
    assert report["per_judge"]["j2"]["regular"]["abstained"] == 1


@pytest.mark.parametrize("change", ["failed", "missing", "wrong_id", "pairwise", "bad_count"])
def test_rejects_bad_or_incomplete_controls(pilot, tmp_path, change):
    folder = tmp_path / "s2a"
    path = folder / "control.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if change == "failed":
        rows[-1].update(status="failed", score=None)
    elif change == "missing":
        rows.pop()
    elif change == "wrong_id":
        rows[-1]["sample_id"] = "unpaired"
    elif change == "pairwise":
        rows[-1]["kind"] = "pairwise"
    else:
        plan = json.loads((folder / "run.json").read_text())
        plan["pointwise_requests_per_judge"] += 1
        (folder / "run.json").write_text(json.dumps(plan))
    write_rows(path, rows)
    with pytest.raises(ValueError):
        pilot["report"](tmp_path)
