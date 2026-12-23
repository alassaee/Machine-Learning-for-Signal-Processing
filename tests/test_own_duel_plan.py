"""Synthetic, CPU-only checks for the internal duel experiment."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import own_duel_plan as plan


@pytest.mark.parametrize("direction,n", [("s2a", 1878), ("a2s", 2197)])
def test_balanced_allocation_and_pilot_isolation(direction, n):
    ids = [str(i) for i in range(n)]
    public, previous = set(ids[:100]), set(ids[100:112])
    rows = plan.allocate_own(ids, direction, public, previous, 23)
    assert rows == plan.allocate_own(ids[::-1], direction, public, previous, 23)
    assert Counter(r["sample_id"] for r in rows) == Counter(ids)
    assert {r["sample_id"] for r in rows if r["public"]} == public
    pilot = [r for r in rows if r["pilot"]]
    assert len(pilot) == 12 and not {r["sample_id"] for r in pilot} & (public | previous)
    for block in (pilot, rows):
        counts = Counter((r["contrast"], r["labels"]) for r in block)
        assert set(counts) == {(name, m) for name in plan.CONTRASTS[direction] for m in ("ab", "ba")}
        assert max(counts.values()) - min(counts.values()) <= 1
    with pytest.raises(ValueError):
        plan.allocate_own(ids + ids[:1], direction, public, previous, 23)
    with pytest.raises(ValueError):
        plan.allocate_own(ids, direction, {"missing"}, previous, 23)


def test_speech_contrasts_respect_archived_winner_on_rounded_ties():
    row = dict(scores=[0.1, 0.8, 0.2, 0.6, 0.4, 0.9, 0.9, 0.3], chosen=6)
    assert plan.voice_pair(row, "two_batch_first") == (0, 4)
    assert plan.voice_pair(row, "two_batch_winners") == (1, 6)
    assert plan.voice_pair(row, "best8_vs_lowest8") == (6, 0)
    flat = dict(scores=[1.0] * 8, chosen=0)
    assert plan.voice_pair(flat, "best8_vs_lowest8") == (0, 1)
    for invalid in [dict(row, chosen=1), dict(row, chosen=8), dict(row, scores=[0.2])]:
        with pytest.raises(ValueError):
            plan.voice_pair(invalid, "two_batch_winners")


def test_candidate_paths_and_manifest_uniqueness(monkeypatch):
    row = dict(candidate_files=[f"candidates/k_{i}.wav" for i in range(4)], scores=[0.0] * 4)
    assert plan.candidate(Path("test"), "k", row, 2, 4) == Path("test/candidates/k_2.wav")
    for key, index in [("another", 2), ("k", -1), ("k", 4), ("k", True)]:
        with pytest.raises(ValueError):
            plan.candidate(Path("test"), key, row, index, 4)
    monkeypatch.setattr(plan, "read_jsonl", lambda _: [dict(sample_id="k")] * 2)
    with pytest.raises(ValueError):
        plan.index_manifest("synthetic", ["k"])


def test_assembly_uses_own_s2a_choices_and_no_public_baseline(monkeypatch):
    ids = [str(i) for i in range(130)]
    cfg = SimpleNamespace(
        paths=SimpleNamespace(outputs="out", data="data", ttas="ttas"),
        listening=SimpleNamespace(samples="public"),
    )
    monkeypatch.setattr(plan, "load_config", lambda _: cfg)
    monkeypatch.setattr(plan, "EXPECTED_COUNTS", {d: {"test": len(ids)} for d in ("s2a", "a2s")})
    monkeypatch.setattr(plan, "PILOT", Path("pilot"))
    original_glob = Path.glob
    monkeypatch.setattr(
        Path,
        "glob",
        lambda p, pattern: [p / f"{i}.wav" for i in range(100)]
        if p == Path("public/reference_audio")
        else original_glob(p, pattern),
    )
    source = [dict(sample_id=k) for k in ids]
    tables = {Path(f"data/manifests/{d}/test.jsonl"): source for d in ("s2a", "a2s")}

    def entry(k, n, i, name):
        return dict(
            sample_id=k,
            model_extra=dict(
                prior=name,
                chosen=i,
                scores=[int(index == i) for index in range(n)],
                candidate_files=[f"candidates/{k}_{j}.wav" for j in range(n)],
            ),
        )

    tables[Path("out/generations/retrieval_writer_f_n8/A2S/ttas/test/manifest.jsonl")] = [
        entry(k, 8, 6, "voice") for k in ids
    ]
    for name, old, chosen in [("regression", 1, 3), ("flow", 2, 1)]:
        folder = Path(f"out/generations/{name}_f/S2A/ttas/test")
        tables[folder / "manifest.jsonl"] = [entry(k, 4, old, name) for k in ids]
        tables[Path(f"pilot/selector/{name}_choices.jsonl")] = [
            dict(
                sample_id=k,
                prior=name,
                old_chosen=old,
                chosen=chosen,
                scores=[int(i == chosen) for i in range(4)],
                output_file=str(folder / f"candidates/{k}_{chosen}.wav"),
            )
            for k in ids
        ]
    monkeypatch.setattr(plan, "read_jsonl", tables.__getitem__)
    rows = plan.assemble()
    assert len(rows) == 260
    assert len({r["sample_id"] for r in rows if r["pilot"]}) == 24
    for r in rows:
        k = r["sample_id"]
        if r["direction"] == "s2a":
            assert Path(r["context"]) == Path(f"ttas/speech/{k}.wav")
            chosen = {
                "regression_flow_initial": (1, 2),
                "regression_flow_selector": (3, 1),
                "regression_flow_first": (0, 0),
            }[r["contrast"]]
            for side, name, i in zip(("left", "right"), ("regression", "flow"), chosen):
                assert Path(r[side]) == Path(f"out/generations/{name}_f/S2A/ttas/test/candidates/{k}_{i}.wav")
        else:
            assert Path(r["context"]) == Path(f"ttas/audio/{k}.wav")
            assert all("retrieval_writer_f_n8" in r[side] for side in ("left", "right"))
    tables[Path("pilot/selector/flow_choices.jsonl")][0]["old_chosen"] = 3
    with pytest.raises(ValueError, match="Incorrect S2A"):
        plan.assemble()


@pytest.mark.parametrize("labels", ["ab", "ba"])
def test_file_order_and_letter_mapping_are_separate(labels):
    entry = dict(
        direction="a2s",
        contrast="two_batch_first",
        labels=labels,
        pilot=True,
        context="context.wav",
        sample_id="scene",
        left="l.wav",
        right="r.wav",
    )
    rows = [entry, dict(entry, sample_id="not_pilot", pilot=False)]
    standard = plan.build_batch(rows, control=False)
    control = plan.build_batch(rows, control=True)
    assert len(standard) == 4 and len(control) == 2
    assert {r.sample_id for r in control} == {"scene"}
    for batch, mapping in [(standard, labels), (control, labels[::-1])]:
        assert {r.system_first for r in batch} == {True, False}
        for r in batch:
            x, y = mapping.upper()
            assert f"Clip 2 is option {x}. Clip 3 is option {y}." in r.prompt.text
            expected = ["l.wav", "r.wav"] if r.system_first else ["r.wav", "l.wav"]
            assert [clip.path.name for clip in r.prompt.clips] == ["context.wav", *expected]
    with pytest.raises(ValueError, match="Duplicate"):
        plan.build_batch([entry, entry], control=False)


def test_reject_same_decoded_signal_even_if_file_headers_differ(monkeypatch):
    signal = np.array([0.25, -0.5], dtype=np.float32)
    signals = {"context": signal * 0.1, "left": signal, "right": np.column_stack([signal, signal])}
    files = {}
    for key, samples in signals.items():
        stream = BytesIO()
        plan.sf.write(stream, samples, 16000, format="WAV")
        files[key] = stream.getvalue()
    read = plan.sf.read
    monkeypatch.setattr(Path, "open", lambda self, mode: BytesIO(files[self.name]))
    monkeypatch.setattr(plan.sf, "read", lambda path, **kw: read(BytesIO(files[str(path)]), **kw))
    entry = dict(direction="a2s", sample_id="scene", context="context", left="left", right="right")
    assert files["left"] != files["right"]
    with pytest.raises(ValueError, match="Identical outputs"):
        plan.verify_audio([entry])
