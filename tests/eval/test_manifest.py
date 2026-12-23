"""Manifest contract tests against rows shaped like the real SALM export."""

from __future__ import annotations

import json

import pytest

from cosynth.eval.io.manifest import (
    GROUND_TRUTH_SYSTEM,
    ManifestError,
    ground_truth_items,
    load_eval_manifest,
)
from tests.eval.conftest import export_row


def test_s2a_roles_follow_speechaudiolm_convention(dataset):
    manifest, root = dataset(["a1", "a2"], stage="s2a")
    load = load_eval_manifest(manifest, system_id="sys", dataset_root=root)
    assert [i.sample_id for i in load.items] == ["a1", "a2"]
    item = load.items[0]
    assert item.direction == "s2a"
    # S2A: the speech is the context, the ambient clip is the ground truth.
    assert item.input_audio == root / "speech" / "a1.wav"
    assert item.reference_audio == root / "audio" / "a1.wav"
    assert item.generated_audio == manifest.parent / "outputs" / "000000_a1.wav"
    assert item.speech_text == "utterance a1"
    assert item.audio_caption == "caption a1"


def test_a2s_roles_are_swapped(dataset):
    manifest, root = dataset(["b1"], stage="t2s")
    item = load_eval_manifest(manifest, system_id="sys", dataset_root=root).items[0]
    assert item.direction == "a2s"
    assert item.input_audio == root / "audio" / "b1.wav"
    assert item.reference_audio == root / "speech" / "b1.wav"


def test_failed_generations_are_skipped_not_errors(dataset):
    manifest, root = dataset(["c1", "c2", "c3"], statuses={"c2": "error"})
    load = load_eval_manifest(manifest, system_id="sys", dataset_root=root)
    assert [i.sample_id for i in load.items] == ["c1", "c3"]
    assert [p.sample_id for p in load.skipped] == ["c2"]
    assert load.errors == ()


def test_missing_generated_file_is_reported(dataset):
    manifest, root = dataset(["d1", "d2"])
    (manifest.parent / "outputs" / "000001_d2.wav").unlink()
    with pytest.raises(ManifestError, match="generated file does not exist"):
        load_eval_manifest(manifest, system_id="sys", dataset_root=root)
    lenient = load_eval_manifest(manifest, system_id="sys", dataset_root=root, strict=False)
    assert [i.sample_id for i in lenient.items] == ["d1"]
    assert lenient.errors[0].sample_id == "d2"


def test_duplicate_sample_id_is_an_error(dataset):
    dup = export_row("e1", index=0)
    manifest, root = dataset(["e1"], extra_rows=[dup])
    with pytest.raises(ManifestError, match="duplicate sample_id"):
        load_eval_manifest(manifest, system_id="sys", dataset_root=root)


def test_conflicting_direction_is_rejected(dataset):
    manifest, root = dataset(["f1"], stage="s2a")
    with pytest.raises(ManifestError, match="row direction"):
        load_eval_manifest(manifest, system_id="sys", dataset_root=root, direction="a2s")


def test_relative_dataset_paths_need_root(dataset):
    manifest, _ = dataset(["g1"])
    with pytest.raises(ManifestError, match="requires dataset_root"):
        load_eval_manifest(manifest, system_id="sys")


def test_invalid_json_line(dataset):
    manifest, root = dataset(["h1"])
    with manifest.open("a") as handle:
        handle.write("{not json\n")
    with pytest.raises(ManifestError, match="invalid JSON"):
        load_eval_manifest(manifest, system_id="sys", dataset_root=root)


def test_mixed_directions_rejected(dataset):
    other = export_row("i2", stage="a2s", index=1)
    manifest, root = dataset(["i1"], extra_rows=[other])
    with pytest.raises(ManifestError):
        load_eval_manifest(manifest, system_id="sys", dataset_root=root, require_files=False)


def test_ground_truth_items_point_generated_at_reference(dataset):
    manifest, root = dataset(["j1", "j2"])
    items = load_eval_manifest(manifest, system_id="sys", dataset_root=root).items
    gt = ground_truth_items(items)
    assert all(g.system_id == GROUND_TRUTH_SYSTEM for g in gt)
    assert all(g.generated_audio == g.reference_audio for g in gt)
    assert all(g.is_reference for g in gt)
    assert not any(i.is_reference for i in items)


def test_row_without_output_file(dataset):
    bad = export_row("k2", index=1)
    bad["output"] = {"type": "audio"}
    manifest, root = dataset(["k1"], extra_rows=[bad])
    load = load_eval_manifest(manifest, system_id="sys", dataset_root=root, strict=False, require_files=False)
    assert [p.reason for p in load.errors] == ["output has no audio_file/speech_file"]
    assert json.loads(manifest.read_text().splitlines()[0])["sample_id"] == "k1"
