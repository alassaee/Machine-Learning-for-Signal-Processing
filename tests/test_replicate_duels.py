"""Synthetic checks for the public replication. No model, WAV or listening data."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosynth.eval.io.manifest import EvalItem
from cosynth.eval.judges.protocol import PairwiseResult
from scripts import replicate_duels as replication
from scripts.audit_duels import control_summary, decode, paired_summary


def test_balanced_allocation_is_reproducible_and_controls_exclude_the_whole_pilot():
    ids = [str(i) for i in range(100)]
    systems = ["one", "two", "three", "four"]
    pilot = set(ids[:12])
    groups, controls = replication.allocate(ids, systems, pilot, 42)
    assert (groups, controls) == replication.allocate(ids[::-1], systems[::-1], pilot, 42)
    assert set(groups) == set(controls) == set(systems)
    assert sorted(sum(groups.values(), [])) == sorted(ids)
    for name, rows in groups.items():
        assert len(rows) == 25
        assert len(set(controls[name])) == len(controls[name]) == 5
        assert set(controls[name]) <= set(rows) - pilot
    for keys, names, old in [
        (ids[:-1] + ids[:1], systems, pilot),
        (ids, systems[:-1] + systems[:1], pilot),
        (ids, systems, ids[:11] + ["0"]),
        (ids, systems, pilot - {"0"} | {"missing"}),
    ]:
        with pytest.raises(ValueError):
            replication.allocate(keys, names, old, 42)


@pytest.fixture
def pair():
    item = EvalItem("scene", "model", "s2a", Path("input"), Path("candidate"), Path("reference"))
    requests = replication.requests_for({"model": [item]}, "s2a")
    return sorted(requests, key=lambda r: not r.system_first)


def test_reverse_labels_preserves_audio_and_changes_only_the_mapping(pair):
    replication.check_swap(pair)
    reversed_pair = [replication.reverse_labels(r) for r in pair]
    replication.check_swap(reversed_pair)
    for normal, flipped in zip(pair, reversed_pair):
        assert normal.system_first == flipped.system_first
        assert normal.prompt.clips == flipped.prompt.clips
        assert normal.prompt.sha256 != flipped.prompt.sha256
        assert "Clip 2 is option B. Clip 3 is option A." in flipped.prompt.text
        with pytest.raises(ValueError):
            replication.reverse_labels(flipped)


def test_check_swap_rejects_incomplete_duplicate_or_wrong_matches(pair):
    first, second = pair
    for wrong in (
        [first],
        [*pair, first],
        [first, replace(second, system_id="other")],
        [first, replace(second, prompt=first.prompt)],
    ):
        with pytest.raises(ValueError):
            replication.check_swap(wrong)


@pytest.mark.parametrize(
    "letter,normal,flipped",
    [
        ("A", "first", "second"),
        ("B", "second", "first"),
        ("T", "tie", "tie"),
    ],
)
def test_reversed_judge_preserves_raw_letter_and_decodes_the_physical_slot(
    pair,
    monkeypatch,
    letter,
    normal,
    flipped,
):
    server = SimpleNamespace(judge_id="mock", family="mock", model="mock")
    result = PairwiseResult(replication.VERDICTS[letter], "scored", letter)
    monkeypatch.setattr(replication.DuelJudge, "compare", lambda self, request: result)
    response = replication.ReversedJudge(server).compare(replication.reverse_labels(pair[0]))
    assert response.raw_response == letter and response.verdict == flipped
    row = dict(status="scored", raw_responses=[letter], verdict=normal)
    assert decode(row, "ab") == decode(dict(row, verdict=flipped), "ba") == letter
    if normal != flipped:
        with pytest.raises(ValueError):
            decode(row, "ba")
    for invalid in (
        dict(status="failed"),
        dict(error="timeout"),
        dict(raw_responses=[]),
        dict(raw_responses=["A", "B"]),
        dict(raw_responses=["Z"]),
    ):
        with pytest.raises(ValueError):
            decode({**row, **invalid}, "ab")


def test_pair_summary_distinguishes_slot_from_winner_and_does_not_drop_ties():
    stats = paired_summary(["AA", "BB", "AB", "BA", "TT", "AT", "TB"])
    assert stats["n_scenes"] == 7
    assert stats["letters"] == {"A": 5, "B": 5, "T": 4}
    assert stats["winner_changed"] == stats["same_winner"] == 2
    assert stats["two_ties"] == 1 and stats["one_tie"] == 2
    for invalid in ([], ["A"], ["AY"]):
        with pytest.raises(ValueError):
            paired_summary(invalid)


def test_control_summary_aligns_by_scene_then_audio_order():
    normal = {"one": "AA", "two": "BB", "three": "TT"}
    flipped = {"three": "AT", "two": "AA", "one": "AA"}
    stats = control_summary(normal, flipped)
    assert (stats["n_scenes"], stats["n_comparisons"]) == (3, 6)
    assert stats["outcomes"] == {
        "same_letter_switched_slot": 2,
        "same_slot_switched_letter": 2,
        "both_tied": 1,
        "one_tied": 1,
    }
    assert stats["letters_with_labels_ba"] == {"A": 5, "T": 1}
    for wrong in ({"other": "AA"}, dict(flipped, one="A"), dict(flipped, one="AZ")):
        with pytest.raises(ValueError):
            control_summary(normal, wrong)
