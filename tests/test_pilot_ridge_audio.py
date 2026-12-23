import pytest
import torch
import torch.nn.functional as F

from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.data.pairs import PairEmbeddings
from scripts.pilot_ridge_audio import NAME, export, files, matched, predict


def pairs(prefix, n):
    rng = torch.Generator().manual_seed(n)
    return PairEmbeddings(
        [f"{prefix}{i}" for i in range(n)], torch.randn(n, 6, generator=rng), torch.randn(n, 3, generator=rng)
    )


def test_matching_and_seeds():
    val = pairs("v", 15)
    idx = torch.randperm(len(val), generator=torch.Generator().manual_seed(42))[:10]
    settings = dict(
        split="s2a_val",
        seed=42,
        n=10,
        n_candidates=4,
        steps=50,
        guidance=3.0,
        seconds=10.0,
        sample_rate=16000,
        selector="f_es",
        render_seeds=list(range(1000, 1040)),
        ids=val.subset(idx).sample_ids,
    )
    actual, positions = matched(settings, val)
    assert actual["render_seeds"] == list(range(1000, 1040))
    assert torch.equal(idx, positions)
    assert actual["ids"] == settings["ids"]
    for bad in (dict(split="s2a_test"), dict(ids=settings["ids"][::-1]), dict(render_seeds=[1000] * 40)):
        with pytest.raises(ValueError):
            matched({**settings, **bad}, val)


def test_ridge_uses_training_only_and_repeats_the_unit_blend():
    train, val = pairs("t", 30), pairs("v", 15)
    train.speech[:, -1] = 2.0

    class Model:
        def sample(self, x, n_samples):
            assert n_samples == 1
            return F.normalize(x[:, :3])[:, None]

    def standardize(x):
        return F.normalize((x - train.speech.mean(0)) / train.speech.std(0).clamp_min(1e-6))

    x, q = standardize(train.speech), standardize(val.speech)
    y = F.normalize(train.ambience)
    xc = x - x.mean(0)
    coef = torch.linalg.solve(xc.T @ xc + torch.eye(x.shape[1]), xc.T @ (y - y.mean(0)))
    linear = F.normalize((q - x.mean(0)) @ coef + y.mean(0))
    expected = F.normalize(linear + F.normalize(val.speech[:, :3]))
    val.ambience.fill_(float("nan"))
    torch.testing.assert_close(predict(train, val, Model()), expected[:, None].expand(-1, 4, -1))
    with pytest.raises(ValueError, match="overlap"):
        predict(train, train, Model())


def test_export_uses_selected_candidate_and_original_pair(tmp_path):
    settings = dict(ids=["a", "b"], n_candidates=4)
    clips = files(tmp_path, settings)
    (tmp_path / NAME).mkdir()
    for clip in clips:
        clip.touch()
    val = tmp_path / "val.jsonl"
    sources = []
    for sid in settings["ids"]:
        speech, audio = tmp_path / f"{sid}_speech.wav", tmp_path / f"{sid}_audio.wav"
        speech.touch()
        audio.touch()
        sources.append(dict(sample_id=sid, speech_file=speech.name, audio_file=audio.name))
    write_jsonl(sources, val)
    manifest = tmp_path / "s2a" / f"{NAME}.jsonl"
    result = dict(chosen=[0, 0], f=[[0.0, 0.0, 0.8, 0.0], [1.0, 0.0, 0.0, 0.2]])
    with pytest.raises(ValueError, match="Invalid f_es"):
        export(tmp_path, settings, result, manifest, val, tmp_path)
    result["chosen"] = [2, 0]
    panel = export(tmp_path, settings, result, manifest, val, tmp_path)
    assert [x.generated_audio for x in panel.systems[NAME]] == [clips[2], clips[4]]
    assert panel.systems[NAME][0].input_audio == tmp_path / "a_speech.wav"
    assert panel.systems[NAME][1].reference_audio == tmp_path / "b_audio.wav"
    assert {row["study"] for row in read_jsonl(manifest)} == {"validation-hybrid50-v1"}
    with pytest.raises(FileExistsError):
        export(tmp_path, settings, result, manifest, val, tmp_path)
