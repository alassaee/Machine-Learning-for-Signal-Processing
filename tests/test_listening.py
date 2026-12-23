import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from threading import Thread

import pytest

from cosynth.eval.listening import ListeningTest, select_tasks
from scripts.listening_test import ListeningServer

CRITERIA = [
    {"id": "quality", "label": "Qualité", "question": "?"},
    {"id": "fit", "label": "Accord", "question": "?"},
]


def make_test(tmp_path):
    directions = {
        "s2a": {
            "title": "Parole → ambiance",
            "input": {"name": "Parole", "path": str(tmp_path / "speech")},
            "reference": {"name": "Vraie ambiance", "path": str(tmp_path / "audio")},
            "systems": [{"id": "ours", "name": "Notre système", "path": str(tmp_path / "ours")}],
            "criteria": CRITERIA,
        }
    }
    items = [{"id": "a", "caption": "rain", "transcript": "take an umbrella", "ours_text": ""}]
    return ListeningTest(
        directions, items, {"label": "Note globale", "question": "?"}, tmp_path / "ratings.jsonl"
    )


def row(**changes):
    base = {
        "rater": " Yanis ",
        "direction": "s2a",
        "sample_id": "a",
        "system": "ours",
        "position": 1,
        "scores": {"quality": 4, "fit": 5},
        "overall": 80,
    }
    return {**base, **changes}


def test_ratings_are_saved_and_read_back(tmp_path):
    test = make_test(tmp_path)
    assert test.read() == []
    assert test.save([row(), row(system="reference", position=0)]) == 2
    saved = test.read()
    assert [r["system"] for r in saved] == ["ours", "reference"]
    assert saved[0]["rater"] == "Yanis"
    assert saved[0]["scores"] == {"quality": 4, "fit": 5}
    assert "saved_at" in saved[0]


@pytest.mark.parametrize(
    "changes",
    [
        {"rater": "  "},
        {"sample_id": "zzz"},
        {"system": "other"},
        {"scores": {"quality": 4}},
        {"scores": {"quality": 0, "fit": 5}},
        {"overall": 101},
    ],
)
def test_bad_ratings_are_refused_and_nothing_is_written(tmp_path, changes):
    test = make_test(tmp_path)
    with pytest.raises(ValueError):
        test.save([row(), row(**changes)])
    assert test.read() == []


def test_audio_files_only_come_from_known_sources(tmp_path):
    test = make_test(tmp_path)
    assert test.audio_file("s2a", "ours", "a") == tmp_path / "ours" / "a.wav"
    assert test.audio_file("s2a", "input", "a") == tmp_path / "speech" / "a.wav"
    assert test.audio_file("s2a", "other", "a") is None
    assert test.audio_file("s2a", "ours", "../secret") is None
    assert test.audio_file("a2s", "ours", "a") is None
    assert len(test.missing_files()) == 3


def answers():
    return [
        {"position": 0, "scores": {"quality": 1, "fit": 5}, "overall": 0},
        {"position": 1, "scores": {"quality": 4, "fit": 3}, "overall": 100},
    ]


def test_pilot_is_shared_and_avoids_repeating_inputs_across_directions():
    ids = [f"example{i}" for i in range(100)]
    tasks = select_tasks(ids)
    assert tasks == select_tasks(reversed(ids), seed=42)
    assert tasks != select_tasks(ids, seed=17)
    assert [d for d, i in tasks] == ["a2s"] * 6 + ["s2a"] * 6
    assert len({i for d, i in tasks}) == 12
    assert select_tasks(["one"]) == [("a2s", "one"), ("s2a", "one")]
    with pytest.raises(ValueError):
        select_tasks(ids, per_direction=0)


def test_anonymous_codes_survive_restarts_and_are_unique(tmp_path, monkeypatch):
    test = make_test(tmp_path)
    monkeypatch.setattr("secrets.choice", lambda seq: seq[0])
    test.save([row(rater="0000")])  # An old identifier must never be reassigned.
    first = test.start()
    other = test.start()
    assert first["code"] == "0001" and other["code"] == "0002"
    assert first["task"]["clips"] != other["task"]["clips"]
    restarted = make_test(tmp_path)
    assert restarted.resume("0001") == first
    with pytest.raises(ValueError):
        restarted.submit("0001", other["task"]["id"], answers())
    finished = restarted.submit("0001", first["task"]["id"], answers())
    assert finished == {"code": "0001", "done": 1, "total": 1, "task": None}
    assert make_test(tmp_path).resume("0001") == finished
    assert test.resume("0002") == other


def test_complete_multiple_tasks_reloading_between_trials(tmp_path):
    spec = make_test(tmp_path)
    directions = {"a2s": spec.directions["s2a"], **spec.directions}
    items = [{"id": str(i)} for i in range(30)]

    def load(seed=42):
        return ListeningTest(directions, items, spec.overall, spec.ratings, seed=seed)

    state = load().start()
    code = state["code"]
    with pytest.raises(ValueError, match="autre version"):
        load(seed=2).resume(code)
    for k in range(12):
        test = load()
        assert state == test.resume(code)
        assert (state["done"], state["total"]) == (k, 12)
        state = test.submit(code, state["task"]["id"], answers())
    assert state["task"] is None
    saved = test.read()
    assert len(saved) == 24
    assert {(r["direction"], r["sample_id"]) for r in saved} == set(test.tasks)


def test_simultaneous_retries_only_store_one_submission(tmp_path):
    test = make_test(tmp_path)
    state = test.start()

    def send(_):
        return test.submit(state["code"], state["task"]["id"], answers())

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(send, range(8)))
    assert all(r["done"] == 1 for r in results)
    assert len(test.read()) == 2


def test_incomplete_task_is_resumed_without_overwriting_existing_rows(tmp_path):
    test = make_test(tmp_path)
    state = test.start()
    test.save([row(rater=state["code"])])
    (original,) = test.read()
    assert original["study"] == test.study
    restarted = make_test(tmp_path)
    assert restarted.resume(state["code"]) == state
    assert restarted.submit(state["code"], state["task"]["id"], answers())["done"] == 1
    saved = test.read()
    assert len(saved) == 2 and saved[0] == original and saved[1]["system"] == "reference"


@pytest.mark.parametrize(
    "change",
    [
        {"position": 0},
        {"position": 2},
        {"position": True},
        {"system": "ours"},
        {"rater": "other"},
        {"scores": {"quality": 1, "fit": True}},
        {"overall": 50.5},
        {"overall": False},
        {"scores": []},
    ],
)
def test_submission_is_validated_as_a_unit(tmp_path, change):
    test = make_test(tmp_path)
    state = test.start()
    ratings = answers()
    ratings[1].update(change)
    with pytest.raises(ValueError):
        test.submit(state["code"], state["task"]["id"], ratings)
    assert test.read() == []
    assert test.resume(state["code"]) == state


@contextmanager
def serve(test, admin=False):
    with ListeningServer(("127.0.0.1", 0), test, admin=admin) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()

        def request(path, data=None, status=200, headers=None):
            client = HTTPConnection(*server.server_address, timeout=5)
            try:
                if data is not None:
                    client.request(
                        "POST", path, json.dumps(data), {"Content-Type": "application/json; charset=utf-8"}
                    )
                else:
                    client.request("GET", path, headers=headers or {})
                response = client.getresponse()
                payload = response.read()
                assert response.status == status, payload[:100]
                if response.headers.get_content_type() == "application/json":
                    return json.loads(payload)
                return payload
            finally:
                client.close()

        try:
            yield request
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_blind_http_contract_and_audio_mapping(tmp_path, capsys):
    test = make_test(tmp_path)
    for source, path in test.sources("s2a").items():
        path.mkdir()
        (path / "a.wav").write_bytes(b"RIFF" + source.encode())
    with serve(test) as request:
        data = request("/api/data")
        assert set(data) == {"total", "directions", "overall"}
        assert set(data["directions"]["s2a"]) == {"title", "input", "criteria"}
        for path in (
            "/admin",
            "/admin/api/data",
            "/admin/api/ratings",
            "/api/ratings",
            "/audio/s2a/ours/a.wav",
        ):
            assert "error" in request(path, status=404)
        assert "error" in request("/api/start", {"rater": "someone"}, status=400)
        for code in ["0000", 1234, " 1 2", None]:
            assert "error" in request("/api/resume", {"code": code}, status=400)
        state = request("/api/start", {})
        task = state["task"]
        assert set(task) == {"id", "direction", "input", "clips"}
        for path in [task["input"], *task["clips"]]:
            assert re.fullmatch(r"/audio/[0-9a-f]{32}\.wav", path)
        assert request(task["input"]) == b"RIFFinput"
        assert request(task["input"], status=206, headers={"Range": "bytes=0-3"}) == b"RIFF"
        request(task["input"], status=416, headers={"Range": "bytes=999-"})
        clips = [request(url)[4:].decode() for url in task["clips"]]
        code = state["code"]
        assert request("/api/resume", {"code": code}) == state
        body = {"code": code, "task": task["id"], "ratings": answers()[:1]}
        assert "error" in request("/api/ratings", body, status=400)
        body["ratings"] = answers()
        assert request("/api/ratings", body)["done"] == 1
        assert request("/api/ratings", body)["done"] == 1
        assert [r["system"] for r in test.read()] == clips
        assert request("/api/resume", {"code": code})["task"] is None
    assert "127.0.0.1" not in capsys.readouterr().err


def test_admin_requires_explicit_loopback_and_is_read_only(tmp_path):
    test = make_test(tmp_path)
    test.save([row()])
    with pytest.raises(ValueError):
        ListeningServer(("0.0.0.0", 0), test, admin=True)
    with serve(test, admin=True) as request:
        assert request("/admin/api/ratings") == test.read()
        assert request("/admin/api/data")["items"] == test.items
        assert "items" not in request("/api/data")
        request("/admin/api/ratings", [row()], status=404)
        request("/api/ratings", status=404)
        assert len(test.read()) == 1
