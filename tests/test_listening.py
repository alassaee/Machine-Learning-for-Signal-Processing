import pytest

from cosynth.eval.listening import ListeningTest

CRITERIA = [{"id": "quality", "label": "Qualité", "question": "?"}, {"id": "fit", "label": "Accord", "question": "?"}]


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
    return ListeningTest(directions, items, {"label": "Note globale", "question": "?"}, tmp_path / "ratings.jsonl")


def row(**changes):
    base = {"rater": " Yanis ", "direction": "s2a", "sample_id": "a", "system": "ours", "position": 1, "scores": {"quality": 4, "fit": 5}, "overall": 80}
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
