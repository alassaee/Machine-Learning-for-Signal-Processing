import pytest

from scripts.plan_audiocaps import candidates, sample


def test_metadata_excludes_entire_video_and_folds_captions():
    row = {"youtube_id": "0123456789a", "audiocap_id": "9", "start_time": "30"}
    blocked = "xx123456789"
    pool = candidates([row, dict(row, audiocap_id="13"), dict(row, youtube_id=blocked)], {blocked}, "test")
    assert list(pool) == [row["youtube_id"]]
    assert pool[row["youtube_id"]]["caption_ids"] == [9, 13]
    with pytest.raises(ValueError, match="Duplicate"):
        candidates([row, row], set(), "test")
    with pytest.raises(ValueError, match="offset"):
        candidates([row, dict(row, start_time="0", audiocap_id="10")], set(), "test")


def test_shortlist_is_balanced_repeatable_and_without_replacement():
    a = {f"v{i}": {"youtube_id": f"v{i}", "split": "val"} for i in range(110)}
    b = {f"t{i}": {"youtube_id": f"t{i}", "split": "test"} for i in range(240)}
    selected = sample(a, b)
    assert selected == sample(dict(reversed(list(a.items()))), b)
    assert len(selected) == len({s["youtube_id"] for s in selected}) == 300
    assert [r for r in selected if r["pilot"]] == selected[:30]
    assert sum(r["split"] == "val" for r in selected[:30]) == 10
    with pytest.raises(ValueError, match="disjoint"):
        sample(a, {**b, "v0": a["v0"]})
