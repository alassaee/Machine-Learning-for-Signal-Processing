import pytest
import torch

from cosynth.data.manifests import read_jsonl, write_jsonl
from scripts.pilot_hybrid_audio import VARIANTS, blend, dump, export_manifests, score, snapshot
from scripts.pilot_selection import select


def test_average_rank_ties_use_f_then_candidate_order():
    f = torch.tensor([[0.9, 0.8, 0.7], [0.1, 0.1, 0.1]])
    cos = torch.tensor([[0.7, 0.8, 0.9], [0.1, 0.1, 0.1]])
    choices = select(f, cos)
    assert choices["f_es"].tolist() == [0, 0]
    assert choices["mlp_cos"].tolist() == [2, 0]
    assert choices["mean_rank"].tolist() == [0, 0]


def test_snapshot_selects_matching_local_cache_only(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    base = tmp_path / "hub/models--lab--model/snapshots"
    (base / "first").mkdir(parents=True)
    (base / "second").mkdir()
    (base / "first/config.json").touch()
    assert snapshot("lab/model", "config.json") == base / "first"
    (base / "second/config.json").touch()
    with pytest.raises(RuntimeError):
        snapshot("lab/model", "config.json")


def test_same_flow_draws_in_hybrid():
    reg = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    flow = torch.tensor([[[0.0, 1.0], [0.0, -1.0]]])
    variants = blend(reg, flow)
    assert variants["flow"] is flow
    assert variants["regression"] is reg
    torch.testing.assert_close(variants["hybrid_50_50"], (reg + flow) / 2**0.5)
    with pytest.raises(ValueError):
        blend(reg[0], flow)


def test_selection_uses_selector_scores_and_not_targets():
    e = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [-1.0, 0.0]]])
    refs = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    scores = torch.tensor([[0.0, 0.5], [0.9, 0.4]])
    metrics = score(e, refs, scores)
    assert metrics["selected"].tolist() == [0.0, -1.0]
    assert metrics["average"].tolist() == [0.5, 0.0]
    assert metrics["best"].tolist() == [1.0, 1.0]
    assert metrics["first"].tolist() == [1.0, -1.0]
    assert metrics["diversity"].tolist() == [1.0, 2.0]


def test_export_validation_choices_preserves_sources_and_results(tmp_path):
    dest = tmp_path / "manifests"
    manifest = tmp_path / "val.jsonl"
    speech, audio = tmp_path / "context.wav", tmp_path / "scene.wav"
    speech.touch()
    audio.touch()
    write_jsonl([dict(sample_id="a", speech_file=speech.name, audio_file=audio.name)], manifest)
    dump(
        tmp_path / "settings.json",
        dict(split="s2a_val", selector="f_es", n=1, ids=["a"], steps=50, n_candidates=2),
    )
    for name in VARIANTS:
        (tmp_path / name).mkdir()
        (tmp_path / name / "a_1.wav").touch()
    results = {name: dict(chosen=[1], f=[[0.0, 1.0]], all_cosines=[[1.0, 0.0]]) for name in VARIANTS}
    result_path = tmp_path / "results.json"
    dump(result_path, results)
    before = result_path.read_bytes()
    panel = export_manifests(tmp_path, dest, manifest, tmp_path)
    assert result_path.read_bytes() == before
    assert panel.systems["ground_truth"][0].generated_audio == audio
    for name in VARIANTS:
        (item,) = panel.systems[name]
        assert item.generated_audio == tmp_path / name / "a_1.wav"
        assert item.input_audio == speech and item.reference_audio == audio
        assert read_jsonl(dest / "s2a" / f"{name}.jsonl")[0]["study"] == "validation-hybrid50-v1"
    with pytest.raises(FileExistsError):
        export_manifests(tmp_path, dest, manifest, tmp_path)
    results["flow"]["chosen"] = [0]
    dump(result_path, results)
    with pytest.raises(ValueError, match="Invalid f_es choice"):
        export_manifests(tmp_path, tmp_path / "bad", manifest, tmp_path)
    write_jsonl([], manifest)
    with pytest.raises(ValueError, match="validation IDs"):
        export_manifests(tmp_path, tmp_path / "bad", manifest, tmp_path)
    assert not (tmp_path / "bad").exists()
