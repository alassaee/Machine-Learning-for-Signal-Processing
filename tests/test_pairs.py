import torch

from cosynth.data.manifests import compat_half
from cosynth.data.pairs import PairEmbeddings
from cosynth.data.synthetic import synthetic_pairs


def test_pairs_save_load_and_subset(tmp_path):
    pairs = PairEmbeddings(["a", "b", "c"], torch.randn(3, 4), torch.randn(3, 2))
    path = tmp_path / "nested" / "pairs.pt"
    pairs.save(path)
    loaded = PairEmbeddings.load(path)
    assert loaded.sample_ids == ["a", "b", "c"]
    assert torch.equal(loaded.speech, pairs.speech)
    subset = loaded.subset([2, 0])
    assert subset.sample_ids == ["c", "a"]
    assert torch.equal(subset.ambience, pairs.ambience[[2, 0]])


def test_select_keeps_the_requested_order_and_rejects_unknown_ids():
    pairs = PairEmbeddings(["a", "b", "c"], torch.arange(3.0)[:, None], torch.arange(3.0)[:, None])
    selected = pairs.select(["c", "a"])
    assert selected.sample_ids == ["c", "a"]
    assert selected.speech[:, 0].tolist() == [2.0, 0.0]
    try:
        pairs.select(["a", "zzz"])
    except KeyError:
        return
    raise AssertionError("unknown id was accepted")


def test_synthetic_pairs_are_deterministic_and_unit_norm():
    first, scenes, centers = synthetic_pairs(50, speech_dim=8, embed_dim=4, n_scenes=4, sample_seed=3)
    second, _, _ = synthetic_pairs(50, speech_dim=8, embed_dim=4, n_scenes=4, sample_seed=3)
    assert torch.equal(first.speech, second.speech)
    assert torch.allclose(first.ambience.norm(dim=-1), torch.ones(50), atol=1e-5)
    assert scenes.max() < 4
    assert centers.shape == (4, 4)


def test_compat_half_is_stable_and_balanced():
    ids = [f"clip{i}" for i in range(2000)]
    halves = [compat_half(i) for i in ids]
    assert halves == [compat_half(i) for i in ids]
    assert set(halves) == {"f", "f_eval"}
    assert 900 < halves.count("f") < 1100
