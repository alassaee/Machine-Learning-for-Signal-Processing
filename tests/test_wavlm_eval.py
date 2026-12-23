from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cosynth.data.manifests import compat_half
from cosynth.data.pairs import PairEmbeddings
from scripts import cache_wavlm_eval as cache
from scripts.audit_prior_filter import full_speech
from scripts.score_wavlm_eval import public_contrasts, selection_effect


def test_matching_ids_and_no_leakage():
    keys = [str(i) for i in range(30)]
    train = [k for k in keys if compat_half(k) == "f_eval"]
    select = [k for k in keys if compat_half(k) == "f"]
    cache.verify_ids(train, select, ["val"], ["test"])
    with pytest.raises(ValueError, match="Overlap"):
        cache.verify_ids(train, select, ["val"], [train[0]])
    with pytest.raises(ValueError, match="Incorrect"):
        cache.verify_ids(select, train, ["val"], ["test"])
    with pytest.raises(ValueError, match="duplicate"):
        cache.verify_ids(train, select, ["val"], ["test", "test"])


def test_filter_effect_keeps_denominators_distinct():
    report = selection_effect(
        [0.6, 0.8, 0.4, 0.2], [True, True, False, False], [True, True, True, False], draws=200
    )
    assert report["kept"]["n"] == 2 and report["excluded_scored"]["n"] == 1
    assert report["unscored"]["mean"] == 0.2
    assert report["kept_minus_all"]["delta"] == pytest.approx(0.2)
    assert report["kept_minus_all_scored"]["delta"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="Invalid"):
        selection_effect([0.2, 0.4], [True, False], [False, True])


def test_filter_constant_scores():
    result = selection_effect([0.5] * 4, [1, 0, 1, 1], [1, 1, 1, 1], draws=100)
    assert result["unscored"] == {"n": 0, "mean": None}
    assert result["kept_minus_all"]["ci95"] == [0.0, 0.0]


def test_duration_bucketing_preserves_manifest_order(tmp_path, monkeypatch):
    paths = []
    for i in [8, 7, 2, 4, 6]:
        path = tmp_path / str(i)
        path.write_bytes(b"x" * i)
        paths.append(path)
    monkeypatch.setattr(cache, "load_mono", lambda p, sr: torch.ones(int(Path(p).name)))

    def fake_encoder(waves, *, pad_to_multiple_of):
        assert pad_to_multiple_of == 8000
        return torch.tensor([len(w) for w in waves])[:, None].expand(-1, 2048), []

    result = cache.wavlm_features(fake_encoder, paths, 3, "test")
    assert result[:, 0].tolist() == [8, 7, 2, 4, 6]


def test_speech_cache_joins_by_id_including_excluded_examples(tmp_path):
    cfg = SimpleNamespace(paths=SimpleNamespace(cache=tmp_path), models=SimpleNamespace(whisper="encoder"))
    data = PairEmbeddings(["a", "b", "c"], torch.zeros(3, 3), torch.arange(3.0)[:, None])
    cached = PairEmbeddings(["c", "a"], torch.tensor([[5.0], [2.0]]), torch.tensor([[2.0], [0.0]]))
    cached.save(tmp_path / "embeddings/all_test.pt")
    extra = {"ids": ["b"], "speech": torch.tensor([[4.0]]), "model": "encoder"}
    torch.save(extra, tmp_path / "extra_whisper.pt")
    result = full_speech(cfg, data, "cpu", tmp_path)
    assert result[:, 0].tolist() == [2, 4, 5]
    torch.save({**extra, "ids": ["other"]}, tmp_path / "extra_whisper.pt")
    with pytest.raises(ValueError, match="Changed"):
        full_speech(cfg, data, "cpu", tmp_path)


def test_public_contrasts_use_same_public_identifiers():
    rows = []
    for d, systems in [
        ("a2s", ["ours", "paper_flat", "paper_hierarchical"]),
        ("s2a", ["ours", "flow", "paper_direct"]),
    ]:
        for name in ["reference", "paper_cascade", *systems]:
            for i in reversed(range(100)) if name == "ours" else range(100):
                rows.append(dict(direction=d, system=name, sample_id=str(i), matched=i / 100))
    results = public_contrasts(rows)
    assert len(results) == 7 and all(r["mean_delta"]["high"] == 0 for r in results)
    with pytest.raises(ValueError, match="Unpaired"):
        public_contrasts(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        public_contrasts(rows + rows[:1])
