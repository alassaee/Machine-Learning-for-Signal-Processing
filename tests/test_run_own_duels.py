"""End-to-end checks for checkpointing and resuming without loading model weights."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from scripts import run_own_duels as run


def setup_duels(tmp_path, monkeypatch):
    args = SimpleNamespace(
        out=tmp_path / "own", models=tmp_path, server=tmp_path / "server", device="test", pilot_only=True
    )
    args.out.mkdir()
    initial = tmp_path / "duels"
    initial.mkdir()
    specs = {
        k: dict(model=k, family=v[0], model_sha256="same", projector=k, projector_sha256="same")
        for k, v in run.MODELS.items()
    }
    (initial / "run.json").write_text(
        json.dumps(
            dict(
                criterion=run.CRITERION,
                judges=specs,
                server_sha256="same",
                options=run.OPTIONS,
                device="test",
            )
        ),
        encoding="utf-8",
    )
    entries = [
        dict(
            sample_id=str(i),
            direction=["s2a", "a2s"][i % 2],
            pilot=i < 24,
            contrast="test",
            labels=["ab", "ba"][i // 2 % 2],
            public=False,
            left="left.wav",
            right="right.wav",
            context="input.wav",
        )
        for i in range(26)
    ]
    calls = []

    @contextmanager
    def local(*args, judge_id, family, **kwargs):
        def respond(*args):
            calls.append(judge_id)
            return {"choices": [{"message": {"content": "A"}}]}

        yield SimpleNamespace(judge_id=judge_id, model=judge_id, family=family, request=respond)

    monkeypatch.setattr(run, "PILOT", tmp_path)
    monkeypatch.setattr(run, "assemble", lambda: entries)
    monkeypatch.setattr(run, "sha256", lambda path: "same")

    def verify(batch, *, durations):
        durations.update({"left.wav": 0.04, "right.wav": 1.0, "input.wav": 1.0})
        return {key: key for key in durations}

    monkeypatch.setattr(run, "verify_audio", verify)
    monkeypatch.setattr(run, "local_server", local)
    monkeypatch.setattr("scripts.pilot_local_duels.encode_wav", str)
    return args, calls, entries


def test_pilot_then_full_and_relaunch_without_rescoring(tmp_path, monkeypatch):
    args, calls, entries = setup_duels(tmp_path, monkeypatch)
    run.execute(args, run.Tracker(args.out))
    assert len(calls) == 192
    assert (args.out / "CONTROLE.md").exists() and not (args.out / "rest").exists()
    args.pilot_only = False
    run.execute(args, run.Tracker(args.out))
    assert len(calls) == 200
    run.execute(args, run.Tracker(args.out))
    assert len(calls) == 200
    status = json.loads((args.out / "status.json").read_text(encoding="utf-8"))
    assert status["expected"] == status["scored"] == 200
    summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] and summary["main"]["scored"] == 104
    results = summary["directions"]["s2a"]["voxtral"]
    assert results["all"]["winner_changed"] == 13
    assert results["without_short_clips"]["n_expected"] == 0
    assert results["label_control"]["outcomes"] == {"same_letter_switched_slot": 24}
    assert "| Ambiance | Voxtral Mini | 13 / 13 | 26 |" in (args.out / "RESULTATS.md").read_text(
        encoding="utf-8"
    )
    entries[0]["labels"] = "ba"
    with pytest.raises(ValueError, match="Different experiment"):
        run.execute(args, run.Tracker(args.out))


def test_pause_preserves_completed_judgments(tmp_path, monkeypatch):
    args, calls, _ = setup_duels(tmp_path, monkeypatch)
    track = run.Tracker(args.out)

    def interrupt():
        if len(calls) == 3:
            raise run.Paused

    monkeypatch.setattr(track, "check_pause", interrupt)
    with pytest.raises(run.Paused):
        run.execute(args, track)
    assert len(calls) == 3
    run.execute(args, run.Tracker(args.out))
    assert len(calls) == 192
