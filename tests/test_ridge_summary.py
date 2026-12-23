"""Selector listening summary on synthetic votes only."""

import json
from types import SimpleNamespace

import pytest

from cosynth.eval.ridge_summary import summarize_ridge


def design():
    systems = {
        "a2s": ["reference", "ours", "flat", "hierarchical", "cascade"],
        "s2a": ["reference", "ours", "flow", "direct", "cascade", "regression_selector", "flow_selector"],
    }
    aliases = {("s2a", i): {"flow_selector": "flow"} for i in range(2, 6)}
    for i in (4, 5):
        aliases["s2a", i]["regression_selector"] = "ours"
    return SimpleNamespace(
        tasks=[(d, i) for d in systems for i in range(6)],
        systems=systems.__getitem__,
        aliases=aliases,
        study="new",
        read=lambda: [],
    )


def votes(test, person):
    rows = []
    for direction, sample in test.tasks:
        for name in test.systems(direction):
            if name in test.aliases.get((direction, sample), {}):
                continue
            rows.append(
                dict(
                    study=test.study,
                    rater=person,
                    direction=direction,
                    sample_id=sample,
                    system=name,
                    overall=50,
                    scores={"quality": 3, "fit": 4},
                )
            )
    return rows


def test_ridge_excludes_other_studies_and_partial_grids():
    test = design()
    empty = summarize_ridge(test)
    assert empty["complete"] == empty["partial"] == empty["ratings"] == 0
    assert empty["per_listener"] == 66
    assert empty["systems"]["s2a"]["flow_selector"] == {"n": 0, "shared": 0, "overall": None, "scores": {}}
    for comparison in empty["comparisons"]:
        assert comparison["delta"] is None and comparison["changed_delta"] is None
        assert comparison["wins"] == comparison["ties"] == comparison["losses"] == 0
    rows = votes(test, "participant-A")
    test.read = lambda: [dict(row, study="old") for row in rows] + rows[:-1] + [rows[0]]
    assert summarize_ridge(test) == {**empty, "partial": 1}


def test_ridge_paired_deltas_and_wins_count_scenes_not_votes():
    test = design()
    rows = []
    # The first changed regression scene is a tie after averaging the two listeners.
    for person, first in [("participant-A", 80), ("participant-B", 20)]:
        for row in votes(test, person):
            if row["system"] == "regression_selector":
                row["overall"] = [first, 60, 80, 30][row["sample_id"]]
                row["scores"]["quality"] = 5
            elif row["system"] == "flow_selector":
                row["overall"] = 20
            rows.append(row)
    partial = votes(test, "participant-C")[:-1]
    previous = dict(rows[0], overall=0)
    test.read = lambda: [previous, *rows, *partial]
    result = summarize_ridge(test)
    assert "participant-" not in json.dumps(result, allow_nan=False)
    assert (result["complete"], result["partial"], result["ratings"]) == (2, 1, 132)
    assert result["systems"]["a2s"]["reference"]["overall"] == 50
    assert result["systems"]["s2a"]["regression_selector"] == {
        "n": 12,
        "shared": 4,
        "overall": pytest.approx(50 + 20 / 6),
        "scores": {"quality": pytest.approx(26 / 6), "fit": 4},
    }
    assert result["systems"]["s2a"]["flow_selector"]["shared"] == 8
    assert result["comparisons"] == [
        dict(
            baseline="ours",
            ridge="regression_selector",
            scenes=6,
            changed=4,
            delta=pytest.approx(20 / 6),
            changed_delta=5,
            wins=2,
            ties=1,
            losses=1,
        ),
        dict(
            baseline="flow",
            ridge="flow_selector",
            scenes=6,
            changed=2,
            delta=-10,
            changed_delta=-30,
            wins=0,
            ties=0,
            losses=2,
        ),
    ]


def test_unchanged_choices_have_zero_effect_and_no_pairwise_verdict():
    test = design()
    for i in range(6):
        test.aliases["s2a", i] = {"flow_selector": "flow", "regression_selector": "ours"}
    test.read = lambda: votes(test, "participant-A")
    result = summarize_ridge(test)
    assert result["ratings"] == 60
    for comparison in result["comparisons"]:
        assert comparison["wins"] == comparison["ties"] == comparison["losses"] == comparison["changed"] == 0
        assert comparison["delta"] == 0 and comparison["changed_delta"] is None


def test_reject_noncanonical_votes_and_ambiguous_sharing():
    test = design()
    rows = votes(test, "participant-A")
    test.read = lambda: [*rows, dict(rows[-1], system="flow_selector")]
    with pytest.raises(ValueError, match="Unexpected rating"):
        summarize_ridge(test)
    test.aliases["s2a", 4]["regression_selector"] = "flow_selector"
    with pytest.raises(ValueError, match="directly rated"):
        summarize_ridge(test)
