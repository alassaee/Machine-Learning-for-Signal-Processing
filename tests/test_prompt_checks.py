"""Synthetic checks for the experiments. No downloads, servers or participant data."""

from collections import Counter
from pathlib import Path

import pytest

from cosynth.eval.io.manifest import EvalItem
from scripts import diagnose_prompt_bias as diagnosis
from scripts import probe_duel_prompt as probe
from scripts import probe_gemma_local as gemma
from scripts import replicate_duel_prompt as repeat
from scripts.listening_snapshot import complete_grids
from scripts.own_duel_plan import CONTRASTS
from scripts.pilot_local_duels import requests_for


def test_only_complete_same_study_grids_and_latest_value():
    units = {("a2s", "k", "ours"), ("s2a", "k", "ours")}
    a = dict(direction="a2s", sample_id="k", system="ours", rater=1, study="current", overall=30)
    b = dict(a, direction="s2a")
    rows = [a, b, dict(a, overall=50), dict(a, rater=2), dict(b, rater=2, study="old")]
    grids, excluded = complete_grids(rows, "current", units)
    assert len(grids) == 1 and excluded == 1
    assert grids[0]["a2s", "k", "ours"]["overall"] == 50
    with pytest.raises(ValueError):
        complete_grids(rows + [dict(a, sample_id="unknown")], "current", units)


@pytest.mark.parametrize("direction", ["a2s", "s2a"])
def test_controlled_edits_preserve_audio(direction, monkeypatch):
    item = EvalItem("x", "one", direction, Path("in"), Path("x"), Path("y"))
    monkeypatch.setattr(probe, "encode_wav", str)
    for r in requests_for({"one": [item]}, direction):
        source, opts = probe.variants(r.prompt, "original")
        legend, decoding = probe.variants(r.prompt, "legend")
        assert opts == decoding == probe.OPTIONS
        assert source[:3] == legend[:3]
        assert legend[-1]["text"] == repeat.edits(source[-1]["text"])
        assert "Clip 2 is option A. Clip 3 is option B." in legend[-1]["text"]
        assert repeat.edits(source[-1]["text"].replace("is option A.", "is option B.")).endswith(
            legend[-1]["text"].split("Judge only")[1]
        )
        for arm in probe.ARMS:
            data, parameters = probe.variants(r.prompt, arm)
            assert [p for p in data if p["type"] == "input_audio"] == source[:3]
            if arm == "free":
                assert "grammar" not in parameters and parameters["max_tokens"] == 24
            if arm == "grammar_order":
                assert parameters["grammar"] == "root ::= [TBA]" and data == source
        for control in ["neutral", "tie_first"]:
            parts, options = repeat.more_controls(r, control)
            assert parts[:3] == source[:3] and options == opts


def test_followup_balances_assignments_excludes_earlier_ids():
    rows = [
        dict(pilot=False, public=False, direction=d, labels=m, contrast=c, sample_id=f"{d}{c}{m}{i}")
        for d, names in CONTRASTS.items()
        for c in names
        for m in ["ab", "ba"]
        for i in range(6)
    ]
    rows[0]["public"] = True
    rows[1]["pilot"] = True
    exclude = {rows[2]["sample_id"]}
    selected = repeat.select(dict(entries=rows), exclude)
    assert len({e["sample_id"] for e in selected}) == 24
    assert all(e not in rows[:3] for e in selected)
    assert selected == repeat.select(dict(entries=rows[::-1]), exclude)
    assert set(Counter((e["direction"], e["contrast"], e["labels"]) for e in selected).values()) == {2}
    with pytest.raises(ValueError):
        repeat.select(dict(entries=rows[:30]), exclude)


def test_count_direct_changes_separately_from_ties():
    rows = [
        dict(
            sha=str(i),
            raw=c,
            text=diagnosis.ORIGINAL,
            options=probe.OPTIONS,
            contrast="test",
            forward=True,
            direction="a2s",
        )
        for i, c in enumerate("AABTT")
    ]
    edited = [dict(r, raw=c, text=diagnosis.FLIPPED) for r, c in zip(rows, "BATTA")]
    data = diagnosis.paired(rows, edited[::-1], 5)
    assert (data["changes"], data["flips"], data["one_tie"], data["same_tie"]) == (3, 1, 2, 1)
    with pytest.raises(ValueError):
        diagnosis.paired(rows, edited[:-1], 5)
    edited[0]["text"] += "extra"
    with pytest.raises(ValueError):
        diagnosis.paired(rows, edited, 5)


def test_order_check_looks_at_file_winner_not_letter():
    base = dict(direction="a2s", contrast="test", labels="ba")
    rows = [dict(base, sha=i, raw=c, forward=(i % 2 == 0)) for i, c in enumerate("AABAATTT")]
    index = {
        i: dict(direction="a2s", system_id="test", sample_id=i // 2, system_first=r["forward"])
        for i, r in enumerate(rows)
    }
    assert diagnosis.order_check(rows, index) == dict(same_winner=1, other_winner=1, one_tie=1, two_ties=1)
    changed = [dict(r, raw=c) for r, c in zip(rows, "AABBBAAT")]
    assert diagnosis.scene_changes(rows, changed, index) == dict(neither=1, one=2, both=1)
    with pytest.raises(ValueError):
        diagnosis.order_check(rows[1:], index)


def test_relative_probs_only_over_letters():
    probs = [dict(token=k, prob=v) for k, v in zip("ABT?", [0.25, 0.1, 0.15, 0.5])]
    assert diagnosis.relative_probs({"alternatives": probs}) == pytest.approx(dict(A=0.5, B=0.2, T=0.3))
    with pytest.raises(ValueError):
        diagnosis.relative_probs({"alternatives": probs[:2]})


def test_gemma_uses_same_clips_and_handles_identical_control(monkeypatch):
    item = EvalItem("x", "one", "a2s", Path("in"), Path("x"), Path("y"))
    monkeypatch.setattr(gemma, "encode_wav", str)
    monkeypatch.setattr(probe, "encode_wav", str)
    for req in requests_for({"one": [item]}, "a2s"):
        for arm in ("original", "legend"):
            assert gemma.make_parts(req, arm) == probe.variants(req.prompt, arm)
        parts, opts = gemma.make_parts(req, "identical")
        assert opts == probe.OPTIONS and parts[0] != parts[1] == parts[2]
        assert parts[-1]["text"] == req.prompt.text
        assert gemma.make_parts(req, "original")[0][1] != gemma.make_parts(req, "original")[0][2]
        for arm in ("original", "legend", "identical"):
            reference, opts = gemma.make_parts(req, arm)
            for mode in ("fixed", "free"):
                data, controls = gemma.make_parts(req, f"direct_{mode}_{arm}")
                assert data == reference
                assert controls["chat_template_kwargs"] == {"enable_thinking": False}
                assert ("grammar" in controls) == (mode == "fixed")
                assert controls["max_tokens"] == (1 if mode == "fixed" else 24)
            assert opts == probe.OPTIONS
