"""Exercise anonymous HTTP listening, export, restart and per-scene deduplication."""

import json

import pytest

from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.eval.listening import ListeningTest
from cosynth.eval.ridge_summary import summarize_ridge
from scripts.compare_humans import compare_humans
from scripts.prepare_listening_panel import prepare
from tests.eval.test_summary_integration import point
from tests.test_listening import CRITERIA, serve


def example(tmp_path):
    base = tmp_path / "selector"
    spec = {
        "s2a": {
            "title": "Parole → ambiance",
            "input": {"name": "Parole", "path": tmp_path / "input"},
            "reference": {"name": "Ambiance", "path": tmp_path / "reference"},
            "systems": [{"id": s, "name": s, "path": tmp_path / s / "audio"} for s in ("ours", "flow")],
            "criteria": CRITERIA,
        }
    }
    items = [{"id": k} for k in "abc"]
    for source in ("input", "reference"):
        (tmp_path / source).mkdir()
        for k in "abc":
            (tmp_path / source / f"{k}.wav").write_bytes((source + k).encode())
    for prior, system, changes in [("regression", "ours", "bc"), ("flow", "flow", "c")]:
        root = tmp_path / system
        (root / "audio").mkdir(parents=True)
        (root / "candidates").mkdir()
        rows = []
        for k in "abc":
            initial = (system + k).encode()
            (root / "audio" / f"{k}.wav").write_bytes(initial)
            (root / "candidates" / f"{k}_0.wav").write_bytes(initial)
            (root / "candidates" / f"{k}_1.wav").write_bytes(initial + b"-new")
            chosen = int(k in changes)
            rows.append(
                dict(
                    sample_id=k,
                    prior=prior,
                    old_chosen=0,
                    chosen=chosen,
                    scores=[int(i == chosen) for i in range(4)],
                    output_file=f"{k}_{chosen}.wav",
                )
            )
        write_jsonl(rows, base / f"{prior}_choices.jsonl")

    def load(ridge=True):
        return ListeningTest(
            spec,
            items,
            {},
            tmp_path / ("new.jsonl" if ridge else "old.jsonl"),
            ridge_choices=base if ridge else None,
        )

    return load


def test_shared_audio_is_rated_once_and_keeps_the_right_system(tmp_path):
    load = example(tmp_path)
    old = load(False)
    before = old.start()
    new = load()
    assert old.study != new.study and new.tasks == old.tasks
    assert new.public_data()["excerpts"] == 12
    assert not new.missing_files()
    with serve(new) as get:
        assert "error" in get("/admin/api/ridge", status=404)
        session = get("/api/start", {})
        sizes = []
        while session["task"]:
            task = session["task"]
            assert load().resume(session["code"]) == session
            assert "selector" not in json.dumps(task) and "flow" not in json.dumps(task)
            clips = [get(url) for url in task["clips"]]
            assert len(set(clips)) == len(clips)
            sizes.append(len(clips))
            payload = dict(
                code=session["code"],
                task=task["id"],
                ratings=[
                    dict(
                        position=i,
                        scores={"fit": 3, "quality": 4},
                        overall=90 if wav.endswith(b"-new") else 75,
                    )
                    for i, wav in enumerate(clips)
                ],
            )
            session = get("/api/ratings", payload)
            assert get("/api/ratings", payload) == session
    assert sorted(sizes) == [3, 4, 5]
    assert load(False).resume(before["code"]) == before and old.read() == []
    assert len(new.read()) == 12 and sum(len(r.get("shared_with", [])) for r in new.read()) == 3
    report = summarize_ridge(load())
    assert [c["delta"] for c in report["comparisons"]] == [10, 5]
    assert report["complete"] == 1 and report["ratings"] == 12
    with serve(new, admin=True) as get:
        assert get("/admin/api/ridge") == report
        get("/admin/api/ratings", status=404)
        assert get("/admin/audio/s2a/flow_selector/c.wav") == b"flowc-new"
    paths = prepare(new, tmp_path / "panel")
    exported = read_jsonl(paths["s2a"]["flow_selector"])
    assert {r["sample_id"] for r in exported} == set("abc")
    assert all(r["study"] == new.study for r in exported)
    for row in exported:
        assert row["output_file"] == str(new.audio_file("s2a", "flow_selector", row["sample_id"]).resolve())


def test_replaced_audio_changes_study_and_invalid_choices_fail_closed(tmp_path):
    load = example(tmp_path)
    initial = load()
    session = initial.start()
    (tmp_path / "flow/candidates/c_1.wav").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="autre version"):
        load().resume(session["code"])
    (tmp_path / "ours/audio/a.wav").write_bytes(b"changed selection")
    with pytest.raises(ValueError, match="initial"):
        load()
    path = tmp_path / "selector/regression_choices.jsonl"
    rows = read_jsonl(path)
    rows[0]["chosen"] = 3
    write_jsonl(rows, path)
    with pytest.raises(ValueError, match="incohérent"):
        load()


def test_panel_correlations_do_not_count_a_shared_wav_twice():
    systems = ["flow", "flow_selector"]
    judgments = [point(s, str(i), i, judge_family="mock") for s in systems for i in (1, 2, 3)]
    ratings = [
        dict(
            direction="s2a",
            study="ridge",
            rater="anon",
            sample_id=str(i),
            system="flow",
            scores={"scenario_plausibility": i},
            overall=20 * i,
            shared_with=["flow_selector"],
        )
        for i in (1, 2, 3)
    ]
    report = compare_humans(judgments, ratings, study="ridge")
    assert report["n_ratings"] == report["overall"]["panel"]["n_units"] == 3
    assert report["shared_system_units"] == 3
    assert report["unmatched_panel_systems"] == []
    for s in systems:
        assert report["overall"]["panel_per_system"][s]["n_units"] == 3
    with pytest.raises(ValueError, match="separate rating"):
        compare_humans(judgments, ratings + [dict(ratings[0], system="flow_selector", shared_with=[])])
