"""Pipeline glue and an end-to-end dry run of both scripts on fixture manifests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM
from cosynth.eval.pipeline import estimate_calls, load_systems, parse_system_args
from tests.eval.conftest import REPO_ROOT, export_row, speechaudiolm_root, write_wav


def _two_systems(tmp_path: Path, ids_a, ids_b):
    root = tmp_path / "ttas"
    manifests = {}
    for name, ids in (("sys_a", ids_a), ("sys_b", ids_b)):
        run = tmp_path / name
        rows = []
        for i, sid in enumerate(ids):
            write_wav(root / "speech" / f"{sid}.wav")
            write_wav(root / "audio" / f"{sid}.wav")
            row = export_row(sid, stage="s2a", index=i)
            write_wav(run / row["output"]["audio_file"])
            rows.append(row)
        (run / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifests[name] = run / "manifest.jsonl"
    return manifests, root


def test_parse_system_args():
    assert parse_system_args(["a=/x.jsonl", "b=y.jsonl"]) == {"a": Path("/x.jsonl"), "b": Path("y.jsonl")}
    for bad in (["a"], ["=x"], ["a=x", "a=y"], [f"{GROUND_TRUTH_SYSTEM}=x"], []):
        with pytest.raises(ValueError):
            parse_system_args(bad)


def test_load_systems_keeps_common_samples_and_adds_ground_truth(tmp_path):
    manifests, root = _two_systems(tmp_path, ["s1", "s2", "s3"], ["s2", "s3", "s4"])
    loaded = load_systems(manifests, direction="s2a", dataset_root=root)
    assert list(loaded.systems) == [GROUND_TRUTH_SYSTEM, "sys_a", "sys_b"]
    assert all([i.sample_id for i in items] == ["s2", "s3"] for items in loaded.systems.values())
    assert loaded.dropped == {"sys_a": ["s1"], "sys_b": ["s4"]}
    gt = loaded.systems[GROUND_TRUTH_SYSTEM]
    assert all(item.generated_audio == root / "audio" / f"{item.sample_id}.wav" for item in gt)
    assert [
        i.sample_id
        for i in load_systems(manifests, direction="s2a", dataset_root=root, max_samples=1).systems["sys_a"]
    ] == ["s2"]


def test_estimate_calls():
    settings = {"qwen3_omni": {"backend": "qwen3_omni"}, "gemini": {"backend": "gemini", "n_samples": 5}}
    assert estimate_calls(100, 40, settings) == {"qwen3_omni": 140, "gemini": 540}


def _env():
    return {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}


def test_eval_new_dry_run_end_to_end(tmp_path):
    pytest.importorskip("omegaconf")
    if speechaudiolm_root() is None:
        pytest.skip("SpeechAudioLM checkout not found")
    manifests, root = _two_systems(tmp_path, ["s1", "s2", "s3"], ["s1", "s2", "s3"])
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/eval_new.py",
            "run",
            "--direction",
            "s2a",
            "--dataset-root",
            str(root),
            "--system",
            f"sys_a={manifests['sys_a']}",
            "--system",
            f"sys_b={manifests['sys_b']}",
            "--out",
            str(tmp_path / "out"),
            "--speechaudiolm-root",
            str(speechaudiolm_root()),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_env(),
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    # 3 systems (incl. ground truth) x 3 samples x 5 criteria; pairwise: 2 systems x 3 x 5 x 2 orders.
    assert "pointwise_requests_per_judge: 45" in proc.stdout
    assert "pairwise_requests_per_judge: 60" in proc.stdout
    assert "'gemini': 285" in proc.stdout
    assert not (tmp_path / "out").exists()


def test_eval_paper_plan_prints_one_command_per_metric(tmp_path):
    root = speechaudiolm_root()
    if root is None:
        pytest.skip("SpeechAudioLM checkout not found")
    manifests, _ = _two_systems(tmp_path, ["s1"], ["s1"])
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/eval_paper.py",
            "plan",
            "--direction",
            "s2a",
            "--evaluated-run-id",
            "r1",
            "--system",
            f"sys_a={manifests['sys_a']}",
            "--output-root",
            str(tmp_path / "paper"),
            "--speechaudiolm-root",
            str(root),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_env(),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.strip().splitlines()
    assert [line.split("--metrics ")[1].split()[0] for line in lines] == [
        "fad",
        "kad",
        "inception_score",
        "geval_audio_plausibility",
    ]
    caps = json.loads((tmp_path / "paper" / "model_capabilities.json").read_text())
    assert "sys_a" in caps["models"]
