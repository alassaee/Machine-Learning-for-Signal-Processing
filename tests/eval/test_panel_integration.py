"""Integration between the generators, listening pilot and panel. No external services."""

import json
import sys
from types import SimpleNamespace

import pytest

from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.eval.io.manifest import ManifestError, load_eval_manifest
from cosynth.eval.judges.api_base import HttpError, ResponseCache
from cosynth.eval.judges.gemini import GeminiJudge
from cosynth.eval.judges.protocol import FAILED, SCORED
from cosynth.eval.judges.runner import build_requests, read_judgments, run_panel
from cosynth.eval.judges.stub import SyntheticPrompts
from cosynth.eval.listening import ListeningTest
from cosynth.eval.pipeline import load_systems
from scripts import eval_new
from scripts.prepare_listening_panel import prepare
from tests.eval.conftest import write_wav
from tests.eval.test_api_judges import FakeTransport, gemini_reply


@pytest.mark.parametrize("direction", ["a2s", "s2a"])
def test_native_and_exported_manifest_share_context_and_reference(dataset, direction):
    path, root = dataset(["x"], stage=direction)
    row = read_jsonl(path)[0]
    prompt_field = "audio_file" if direction == "a2s" else "speech_file"
    native = {
        "source": "cosynth",
        "task": direction.upper(),
        "sample_id": "x",
        "output_file": row["output"]["audio_file"],
        "prompt_field": prompt_field,
        "prompt": row["input"][prompt_field],
        "model_extra": {"texts": ["first", "chosen"], "chosen": 1, "transcripts": ["one", "two"]},
    }
    exported = {
        "source": row["input"],
        "task": direction.upper(),
        "sample_id": "x",
        "output_file": str((path.parent / row["output"]["audio_file"]).resolve()),
    }
    write_jsonl([native], path)
    other = path.parent / "exported.jsonl"
    write_jsonl([exported], other)
    loaded = load_systems({"ours": path, "exported": other}, direction=direction, dataset_root=root)
    item = loaded.systems["ours"][0]
    assert item.input_audio == root / native["prompt"]
    assert item.generated_audio == loaded.systems["exported"][0].generated_audio
    assert item.generated_text == ("chosen" if direction == "a2s" else None)
    assert loaded.systems["ground_truth"][0].generated_text is None
    opposite = "a2s" if direction == "s2a" else "s2a"
    with pytest.raises(ManifestError, match="row direction"):
        load_eval_manifest(path, system_id="ours", dataset_root=root, direction=opposite)


def test_cached_failed_calls_are_retried_and_scores_not_duplicated(dataset, tmp_path):
    path, root = dataset(["x"])
    systems = load_systems({"ours": path}, direction="s2a", dataset_root=root).systems
    point, _ = build_requests(systems, SyntheticPrompts(), criteria=["test"], pairwise=False)
    replies = iter(["Feedback: a [RESULT] 2", "invalid", "Feedback: b [RESULT] 5"])
    transport = FakeTransport(lambda _: gemini_reply(next(replies)))
    judge = GeminiJudge(
        "fake",
        api_key="fake",
        transport=transport,
        n_samples=1,
        max_extra_samples=0,
        cache=ResponseCache(tmp_path / "cache"),
    )
    output = tmp_path / "judgments.jsonl"
    first = run_panel([judge], point, output_path=output)
    assert [r["status"] for r in first] == [SCORED, FAILED]
    second = run_panel([judge], point, output_path=output)
    assert [r["score"] for r in second] == [2, 5]
    assert read_judgments(output) == second
    assert len(read_jsonl(output)) == 3  # raw audit history includes the failure
    assert run_panel([judge], point, output_path=output) == second
    assert len(transport.calls) == 3


def test_listening_roundtrip_aligns_wavs_and_carries_only_native_wer_fields(tmp_path):
    ids = ["a", "b", "c", "d"]
    directions = {
        d: {
            "title": d,
            "input": {"name": "in", "path": str(tmp_path / d / "in")},
            "reference": {"name": "ref", "path": str(tmp_path / d / "ref")},
            "systems": [{"id": name, "path": str(tmp_path / d / name)} for name in ["ours", "other"]],
            "criteria": [],
        }
        for d in ("a2s", "s2a")
    }
    test = ListeningTest(
        directions, [{"id": sid} for sid in ids], {}, tmp_path / "ratings.jsonl", per_direction=2
    )
    native = tmp_path / "native.jsonl"
    extra = {"texts": ["hello"], "chosen": 0, "transcripts": ["hello"], "scores": [4]}
    write_jsonl([{"output_file": f"a2s/ours/{sid}.wav", "model_extra": extra} for sid in ids], native)
    for d, sid in test.tasks:
        for folder in test.sources(d).values():
            write_wav(folder / f"{sid}.wav")
    paths = prepare(test, tmp_path / "prepared", native)
    for direction, manifests in paths.items():
        systems = load_systems(manifests, direction=direction, dataset_root=None).systems
        assert set(systems) == {"ours", "other", "ground_truth"}
        assert {item.sample_id for item in systems["ours"]} == {s for d, s in test.tasks if d == direction}
        for system, items in systems.items():
            source = "reference" if system == "ground_truth" else system
            for item in items:
                assert item.generated_audio == test.audio_file(direction, source, item.sample_id)
                assert item.input_audio == test.audio_file(direction, "input", item.sample_id)
        row = read_jsonl(manifests["ours"])[0]
        assert ("model_extra" in row) == (direction == "a2s")
        assert "scores" not in row.get("model_extra", {})
        assert "model_extra" not in read_jsonl(manifests["other"])[0]
    assert not test.sessions.exists() and not test.ratings.exists()


def test_offline_cli_dry_run_resume_retest_summary_and_safety(dataset, tmp_path, monkeypatch):
    path, root = dataset(["a", "b", "c"])
    out = tmp_path / "panel"
    monkeypatch.setenv("TTAS_DATASET_ROOT", str(root))
    run = ["run", "--direction", "s2a", "--system", f"ours={path}", "--out", str(out)]

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["eval_new.py", *args])
        eval_new.main()

    with pytest.raises(SystemExit, match="--allow-api"):
        cli(*run, "--judges", "gemini")
    # Prevent .env reload before the missing-key check.
    config = eval_new.load_config()
    monkeypatch.setattr(eval_new, "load_config", lambda: config)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        cli(*run, "--judges", "gemini", "--allow-api")
    cli(*run, "--offline", "--dry-run")
    assert not out.exists()
    with pytest.raises(SystemExit, match="initial run"):
        cli(*run, "--offline", "--retest")
    cli(*run, "--offline")
    first = (out / "judgments.jsonl").read_bytes()
    cli(*run, "--offline")
    assert (out / "judgments.jsonl").read_bytes() == first
    with pytest.raises(SystemExit, match="Incompatible run"):
        cli(*run, "--offline", "--max-samples", "1")
    cli(*run, "--offline", "--retest")
    repeated = read_judgments(out / "retest" / "judgments.jsonl")
    assert len(repeated) == 3 * 5 * (2 + 2) * 3
    assert repeated[0]["score"] != read_judgments(out / "judgments.jsonl")[0]["score"]
    cli("summarize", "--out", str(out), "--n-bootstrap", "50")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["mode"] == "synthetic" and summary["synthetic"]
    assert summary["run_counts"]["initial"]["complete"]
    assert summary["run_counts"]["retest"]["complete"]
    assert summary["test_retest"]["pointwise"][0]["n_matched"] == 3
    with pytest.raises(SystemExit, match="synthetic"):
        cli("compare", "--out", str(out), "--paper", str(path))
    write_jsonl(list(reversed(read_jsonl(path))), path)
    with pytest.raises(SystemExit, match="Incompatible run"):
        cli(*run, "--offline", "--retest")


def test_cli_hosted_resume_and_retest_use_independent_caches_with_mock_transport(
    dataset, tmp_path, monkeypatch
):
    """Run the API backend against in-memory responses with no network or credentials."""
    path, root = dataset(["a", "b"])
    out = tmp_path / "trial"
    prompts = SyntheticPrompts()
    prompts.source = SimpleNamespace(root=root, commit=None, pointwise_version="fixture")
    weights = {"scenario_plausibility": 0.7, "controlled_detail": 0.3}
    prompts.criterion_weights = lambda direction: weights
    monkeypatch.setattr(eval_new, "SpeechAudioLMPrompts", lambda _: prompts)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("GEMINI_JUDGE_MODEL", "fake")

    def answer(_):
        if len(transport.calls) == 1:
            return HttpError(400, "test failure")
        return gemini_reply("Feedback: ok [RESULT] 3")

    transport = FakeTransport(answer)
    monkeypatch.setattr("cosynth.eval.judges.api_base.UrllibTransport", lambda: transport)
    run = [
        "eval_new.py",
        "run",
        "--direction",
        "s2a",
        "--system",
        f"ours={path}",
        "--out",
        str(out),
        "--dataset-root",
        str(root),
        "--criteria",
        ",".join(weights),
        "--judges",
        "gemini",
        "--no-pairwise",
        "--allow-api",
    ]
    monkeypatch.setattr(sys, "argv", run)
    with pytest.raises(SystemExit, match="Incomplete run"):
        eval_new.main()
    draws = json.loads((out / "run.json").read_text())["judges"]["gemini"]["n_samples"]
    assert len(transport.calls) == 1 + 7 * draws
    eval_new.main()
    assert len(transport.calls) == 1 + 8 * draws
    monkeypatch.setattr(sys, "argv", run + ["--retest"])
    eval_new.main()
    assert len(transport.calls) == 1 + 16 * draws
    eval_new.main()
    assert len(transport.calls) == 1 + 16 * draws
    monkeypatch.setattr(sys, "argv", ["eval_new.py", "summarize", "--out", str(out), "--n-bootstrap", "10"])
    eval_new.main()
    doc = json.loads((out / "summary.json").read_text())
    assert doc["weights"] == weights and doc["run_counts"]["initial"]["failed"] == 0
