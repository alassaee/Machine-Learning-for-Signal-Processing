"""SpeechAudioLM adapter: commands accepted by the real CLI, outputs parsed back."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cosynth.eval.metrics.novelty import copy_rate, nearest_neighbour_distance
from cosynth.eval.metrics.speechaudiolm import (
    PAPER_JUDGE_METRIC,
    evaluate_command,
    find_summaries,
    parse_evaluate_stdout,
    read_geval_criteria,
    read_sample_scores,
    read_summary,
    write_capabilities_config,
)
from tests.eval.conftest import speechaudiolm_root


def test_command_shape(tmp_path):
    cmd = evaluate_command(
        speechaudiolm_root=tmp_path,
        system_id="salm_v1",
        direction="a2s",
        manifest=tmp_path / "m.jsonl",
        evaluated_run_id="run7",
        metric=PAPER_JUDGE_METRIC,
        output_root=tmp_path / "evals",
        criteria=("scenario_plausibility",),
        max_samples=10,
    )
    argv = list(cmd.argv)
    assert argv[:2] == ["python", "evaluate.py"]
    assert argv[argv.index("--stage") + 1] == "a2s"
    assert argv[argv.index("--criteria") + 1] == "scenario_plausibility"
    assert cmd.cwd == tmp_path.resolve()
    with pytest.raises(ValueError, match="G-Eval"):
        evaluate_command(
            speechaudiolm_root=tmp_path,
            system_id="s",
            direction="s2a",
            manifest="m",
            evaluated_run_id="r",
            metric="fad",
            output_root="o",
            criteria=("x",),
        )


def test_parse_stdout_single_and_multi():
    single = parse_evaluate_stdout("summary=/a/summary.json\nmanifest=/a/manifest.jsonl\n", metric="utmos")
    assert single == {"utmos": {"summary": Path("/a/summary.json"), "manifest": Path("/a/manifest.jsonl")}}
    multi = parse_evaluate_stdout("fad.summary=/f/s.json\nkad.summary=/k/s.json")
    assert multi["kad"]["summary"] == Path("/k/s.json")


def test_read_summary_and_manifests(tmp_path):
    summary = {
        "status": "success",
        "metric": {"metric_id": "utmos", "level": "sample", "higher_is_better": True},
        "samples": {"total": 3, "successful": 2},
        "scores": {
            "primary": {"name": "utmos", "value": 3.21, "aggregation": "mean", "higher_is_better": True},
            "statistics": {"mean": 3.21, "count": 2},
        },
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    parsed = read_summary(tmp_path / "summary.json")
    assert (parsed.metric_id, parsed.value, parsed.higher_is_better) == ("utmos", 3.21, True)

    rows = [
        {
            "sample_id": "a",
            "status": "success",
            "output": {
                "score": 4.0,
                "details": {
                    "criteria": {
                        "scenario_plausibility": {"score": 4, "status": "success"},
                        "controlled_detail": {"score": None},
                    }
                },
            },
        },
        {"sample_id": "b", "status": "error", "output": {"score": None}},
    ]
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert read_sample_scores(tmp_path / "manifest.jsonl") == {"a": 4.0}
    assert read_geval_criteria(tmp_path / "manifest.jsonl")["a"] == {
        "scenario_plausibility": 4.0,
        "controlled_detail": None,
    }


def test_capabilities_copy_keeps_existing_models(tmp_path):
    root = tmp_path / "sal"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "model_capabilities.json").write_text(
        json.dumps({"models": {"audiogen": {"tasks": ["T2A"]}}})
    )
    out = write_capabilities_config(root, ["salm_v1", "audiogen"], tmp_path / "caps.json")
    models = json.loads(out.read_text())["models"]
    assert models["salm_v1"]["tasks"] == ["A2S", "S2A"]
    assert models["audiogen"]["tasks"] == ["A2S", "S2A", "T2A"]


def test_real_cli_accepts_command_and_layout_matches_reader(tmp_path, dataset):
    """Dry-run the unmodified SpeechAudioLM evaluate.py with our command line."""
    root = speechaudiolm_root()
    if root is None:
        pytest.skip("SpeechAudioLM checkout not found (set SPEECHAUDIOLM_ROOT)")
    manifest, _ = dataset(["q1", "q2"], stage="s2a")
    caps = write_capabilities_config(root, ["salm_probe"], tmp_path / "caps.json")
    output_root = tmp_path / "evals"
    cmd = evaluate_command(
        speechaudiolm_root=root,
        system_id="salm_probe",
        direction="s2a",
        manifest=manifest,
        evaluated_run_id="run1",
        metric=PAPER_JUDGE_METRIC,
        output_root=output_root,
        capabilities_config=caps,
        python=sys.executable,
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    proc = subprocess.run(
        [*cmd.argv, "--dry-run"], cwd=cmd.cwd, capture_output=True, text=True, env=env, timeout=120
    )
    if proc.returncode != 0 and "No module named" in proc.stderr:
        pytest.skip(f"SpeechAudioLM dependencies missing: {proc.stderr.strip().splitlines()[-1]}")
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["model"] == "salm_probe" and plan["task"] == "S2A" and plan["rows"] == 2

    planned = Path(plan["output_dir"])
    planned.mkdir(parents=True)
    (planned / "summary.json").write_text("{}")
    assert find_summaries(
        output_root, direction="s2a", system_id="salm_probe", metric=PAPER_JUDGE_METRIC
    ) == [planned / "summary.json"]


def test_nearest_neighbour_against_brute_force():
    rng = np.random.default_rng(0)
    bank = rng.normal(size=(1000, 16))
    generated = rng.normal(size=(50, 16))
    generated[:5] = bank[[3, 10, 500, 999, 0]] * 2.5  # exact copies up to scale
    result = nearest_neighbour_distance(generated, bank, chunk_size=97)

    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    sims = unit(generated) @ unit(bank).T
    np.testing.assert_allclose(result.distance, 1 - sims.max(axis=1), atol=1e-5)
    np.testing.assert_array_equal(result.index, sims.argmax(axis=1))
    assert list(result.index[:5]) == [3, 10, 500, 999, 0]
    assert copy_rate(result.distance, threshold=1e-4) == pytest.approx(5 / 50)


def test_nearest_neighbour_rejects_bad_input():
    with pytest.raises(ValueError, match="sizes differ"):
        nearest_neighbour_distance(np.ones((2, 3)), np.ones((2, 4)))
    with pytest.raises(ValueError, match="zero vector"):
        nearest_neighbour_distance(np.zeros((1, 3)), np.ones((2, 3)))
