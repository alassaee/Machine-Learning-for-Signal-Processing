"""Simulated judgments only. No models, network or audio files."""

import json

import pytest

from scripts.own_duel_stats import summarize_own


def scene(index, *, labels="ab", public=False, pilot=False, direction="s2a", contrast="flow"):
    return dict(
        sample_id=f"hidden-{index}",
        direction=direction,
        labels=labels,
        public=public,
        pilot=pilot,
        contrast=contrast,
    )


def orders(entry, letters, *, control=False, judges=("qwen25", "voxtral")):
    ab = (entry["labels"] == "ab") != control
    mapping = {"A": "first" if ab else "second", "B": "second" if ab else "first", "T": "tie"}
    return [
        dict(
            status="scored",
            kind="pairwise",
            criterion="scenario_plausibility",
            judge_id=j,
            system_first=first,
            sample_id=entry["sample_id"],
            direction=entry["direction"],
            system_id=entry["contrast"],
            raw_responses=[token],
            verdict=mapping[token],
        )
        for j in judges
        for first, token in zip((True, False), letters, strict=True)
    ]


def test_order_counts_distinguish_direction_judge_contrast_and_nonpublic():
    a = scene(1, public=True)
    b = scene(2, labels="ba", contrast="other")
    c = scene(1, direction="a2s")
    d = scene(3)
    main = (
        orders(a, "AA")
        + orders(b, "BA", judges=["qwen25"])
        + orders(b, "BB", judges=["voxtral"])
        + orders(c, "TT")
        + orders(d, "AT")
    )
    stats = summarize_own([a, b, c, d], reversed(main), [], require_complete=True)
    assert stats["complete"] and stats["main"] == {"expected": 16, "scored": 16, "failed": 0, "missing": 0}
    assert stats["controls"]["expected"] == 0
    assert "hidden-" not in json.dumps(stats, allow_nan=False)
    q = stats["directions"]["s2a"]["qwen25"]
    assert q["all"]["n_pairs"] == q["all"]["n_expected"] == 3
    assert q["all"]["same_winner"] == q["all"]["winner_changed"] == q["all"]["one_tie"] == 1
    assert q["all"]["letters"] == {"A": 4, "B": 1, "T": 1}
    assert q["all"]["letter_rates"]["A"] == pytest.approx(4 / 6)
    assert q["non_public"]["n_scenes"] == 2
    assert q["per_contrast"]["other"]["patterns"]["BA"] == 1
    assert q["by_labels"]["ab"]["patterns"]["AA"] == 1
    assert stats["directions"]["s2a"]["voxtral"]["all"]["winner_changed"] == 2
    assert stats["directions"]["a2s"]["qwen25"]["all"]["two_ties"] == 1


def test_control_is_grouped_by_actual_letter_mapping_not_chronology():
    a, b = scene(1, pilot=True), scene(2, pilot=True, labels="ba")
    main = orders(a, "AT") + orders(b, "BT")
    controls = orders(a, "AA", control=True) + orders(b, "AT", control=True)
    stats = summarize_own([a, b], main, reversed(controls), require_complete=True)
    check = stats["directions"]["s2a"]["qwen25"]["label_control"]
    assert check["n_scenes"] == check["n_expected"] == 2
    assert check["letters_with_labels_ba"] == {"A": 2, "B": 1, "T": 1}
    assert check["outcomes"] == {
        "same_letter_switched_slot": 1,
        "same_slot_switched_letter": 1,
        "one_tied": 1,
        "both_tied": 1,
    }


def test_incomplete_pairs_and_failed_attempts_do_not_count_as_evidence():
    a = scene(1, pilot=True)
    main = orders(a, "AB")
    main[-1] = dict(main[-1], status="failed", verdict=None, error="timeout", raw_responses=[])
    controls = orders(a, "BA", control=True)[1:]
    stats = summarize_own([a], main, controls)
    assert not stats["complete"]
    assert stats["main"]["failed"] == stats["controls"]["missing"] == 1
    assert stats["directions"]["s2a"]["qwen25"]["all"]["n_pairs"] == 1
    assert stats["directions"]["s2a"]["qwen25"]["label_control"]["n_scenes"] == 0
    empty = stats["directions"]["s2a"]["voxtral"]
    assert empty["all"]["letter_rates"]["T"] is None and empty["label_control"]["n_scenes"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_own([a], main, controls, require_complete=True)
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_own([a], orders(a, "AA"), [], require_complete=True)


def test_prevent_duplicate_and_off_plan_calls_and_incorrect_decoding():
    a = scene(1)
    row = orders(a, "AB")[0]
    for bad in (
        dict(judge_id="unknown"),
        dict(sample_id="unknown"),
        dict(direction="a2s"),
        dict(system_first=1),
        dict(system_id="changed"),
        dict(kind="pointwise"),
        dict(criterion="other"),
        dict(raw_responses=["B"]),
        dict(verdict="tie"),
    ):
        with pytest.raises(ValueError):
            summarize_own([a], [{**row, **bad}], [])
    with pytest.raises(ValueError):
        summarize_own([a], [], [row])
    with pytest.raises(ValueError):
        summarize_own([a], [row, row], [])
    for plan in ([], [a, a], [dict(a, labels="aa")], [dict(a, pilot=0)]):
        with pytest.raises(ValueError):
            summarize_own(plan, [], [])
