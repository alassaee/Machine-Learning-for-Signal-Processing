import json
from types import SimpleNamespace

import pytest
import soundfile as sf
import torch
import torch.nn.functional as F

from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.models.compat import CompatibilityModel
from cosynth.models.prior import RegressionPrior
from cosynth.models.selector import (
    FEATURES,
    VERSION,
    CandidateSelector,
    digest,
    features,
    fit_weights,
    load_selector,
)
from cosynth.pipelines.s2a import SpeechToAmbience, pcm16_waveform
from scripts.selector_experiment import (
    evaluator_checkpoint,
    export_manifests,
    group_cv,
    metrics,
    original_set,
)


def test_pcm16_matches_saved_wav(tmp_path):
    wav = torch.cat((torch.linspace(-1.2, 1.2, 8123), torch.tensor([1.0, -1.0, 1e-6, -1e-6])))
    sf.write(tmp_path / "clip.wav", wav.numpy(), 16000)
    actual, _ = sf.read(tmp_path / "clip.wav", dtype="float32")
    assert torch.equal(pcm16_waveform(wav), torch.from_numpy(actual))


@pytest.fixture
def models():
    torch.manual_seed(3)
    speech = torch.randn(16, 10)
    audio = F.normalize(torch.randn(16, 4, 6), dim=-1)
    compat = CompatibilityModel(10, 6, 12, 8).eval()
    mlp = RegressionPrior(10, 6, 12, 1).eval()
    for m in (compat, mlp):
        m.fit_normalizers(speech, audio[:, 0])
    return speech, audio, compat, mlp


def test_permutation_and_batch_invariance(models):
    speech, audio, compat, mlp = models
    selector = CandidateSelector(compat, mlp, [1, 2, 3, 4, 5])
    perm = [2, 3, 1, 0]
    scores = selector.score_candidates(speech, audio)
    torch.testing.assert_close(selector.score_candidates(speech[:3], audio[:3, perm]), scores[:3, perm])
    assert torch.isfinite(selector.score_candidates(speech, audio[:, :1])).all()
    x = features(speech, audio, compat, mlp)
    torch.testing.assert_close(
        x[:, :, 0].argmax(1),
        compat.score(speech.repeat_interleave(4, 0), audio.flatten(0, 1)).reshape(-1, 4).argmax(1),
    )
    torch.testing.assert_close(x[:, :, 1], (mlp.sample(speech) * audio).sum(-1))
    torch.testing.assert_close(x[:, 0, 3], (audio[:, 0] * audio[:, 1:].mean(1)).sum(-1))


def test_ridge_ignores_offsets_and_constant_features():
    torch.manual_seed(4)
    x = torch.randn(20, 4, 5)
    x[..., 4] = 1
    target = 2 * x[..., 0] - x[..., 2]
    w = fit_weights(x, target, 1e-6)
    torch.testing.assert_close(w, torch.tensor([2.0, 0.0, -1.0, 0.0, 0.0]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fit_weights(x, target), fit_weights(x, target + torch.randn(20, 1)))
    with pytest.raises(ValueError):
        fit_weights(x, target[:, 0])
    with pytest.raises(ValueError):
        fit_weights(x, target * torch.nan)


def test_validation_holds_out_every_prior_for_an_utterance():
    x, y = torch.randn(2, 12, 4, 5), torch.randn(2, 12, 4)
    before = group_cv(x, y)
    y[:, 0, 2] += 200
    after = group_cv(x, y)
    torch.testing.assert_close(before[:, 0], after[:, 0])
    assert not torch.allclose(before[:, 1], after[:, 1])


def test_selector_pipeline_preserves_candidates(models):
    speech, audio, compat, mlp = models
    selector = CandidateSelector(compat, mlp, [0, 1, 0, 0, 0])

    def render(vectors, seeds):
        return list(vectors)

    pipeline = SpeechToAmbience(render, torch.stack, selector=selector)
    batch = pipeline(speech, vectors=audio)
    expected = (audio * mlp.sample(speech)).sum(-1).argmax(1)
    assert [item.chosen for item in batch] == expected.tolist()
    for i, item in enumerate(batch):
        torch.testing.assert_close(torch.stack(item.waveforms), audio[i])
        torch.testing.assert_close(item.best_waveform, audio[i, expected[i]])
    with pytest.raises(ValueError):
        SpeechToAmbience(render, torch.stack, compat=compat, selector=selector)


def test_strict_weight_and_checkpoint_validation(models, tmp_path):
    speech, audio, compat, mlp = models
    cp, rp, path = (tmp_path / n for n in ("f.pt", "p.pt", "selector.json"))
    torch.save(
        {
            "state_dict": compat.state_dict(),
            "config": {"hidden": 12, "output_dim": 8, "dropout": 0.1, "temperature": 0.07},
        },
        cp,
    )
    torch.save(
        {
            "kind": "regression",
            "state_dict": mlp.state_dict(),
            "config": {"regression_hidden": 12, "regression_blocks": 1, "dropout": 0.1},
        },
        rp,
    )
    payload = {
        "version": VERSION,
        "features": FEATURES,
        "weights": [1, 0, 0, 0, 0],
        "split": "s2a_val",
        "development_ids": ["dev1"],
        "checkpoint_sha256": {"compat": digest(cp), "regression": digest(rp)},
    }
    path.write_text(json.dumps(payload))
    selector = load_selector(path, cp, rp)
    torch.testing.assert_close(
        selector.score_candidates(speech, audio), features(speech, audio, compat, mlp)[..., 0]
    )
    with pytest.raises(ValueError, match="checkpoint"):
        load_selector(path, rp, cp)
    duplicate = tmp_path / "duplicate.pt"
    duplicate.write_bytes(cp.read_bytes())
    with pytest.raises(ValueError, match="duplicates"):
        evaluator_checkpoint(duplicate, cp, 10)
    with pytest.raises(ValueError, match="Whisper"):
        evaluator_checkpoint(cp, rp, 3072)
    path.write_text(json.dumps({**payload, "split": "s2a_test"}))
    with pytest.raises(ValueError, match="validation IDs"):
        load_selector(path, cp, rp)
    assert selector.development_ids == {"dev1"}
    with pytest.raises(ValueError):
        CandidateSelector(compat, mlp, [0, 0, 0, 0, float("nan")])


def test_manifest_preserves_saved_ties_and_id_order(tmp_path):
    ids = ["a", "b"]
    for system in ("flow", "regression"):
        folder = tmp_path / (system + "_f") / "S2A/ttas/test"
        folder.mkdir(parents=True)
        rows = [
            dict(
                sample_id=s,
                model_extra=dict(
                    prior=system,
                    chosen=i + 1,
                    scores=[0.5] * 4,
                    candidate_files=[f"candidates/{s}_{j}.wav" for j in range(4)],
                ),
            )
            for i, s in enumerate(ids)
        ]
        (folder / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    paths, picks = original_set(tmp_path, ids)
    assert picks.tolist() == [[1, 2], [1, 2]]
    assert paths[3].name == "a_3.wav"
    with pytest.raises(ValueError):
        original_set(tmp_path, ["a", "z"])


def test_margin_discounts_generic_match():
    targets = torch.eye(4)
    both = torch.stack([targets, F.normalize(torch.ones_like(targets), dim=-1)], dim=1)
    result = metrics(targets, both, torch.ones(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    assert result["old_margin"] == 0 and result["new_margin"] == 1


def test_export_keeps_original_wavs_and_separate_study(tmp_path):
    out = tmp_path / "selector"
    out.mkdir()
    (out / "selector.json").write_text("{}")
    (out / "test_summary.json").write_text(
        json.dumps({"selector_sha256": digest(out / "selector.json"), "n_inputs": 1})
    )
    cfg = SimpleNamespace(
        paths=SimpleNamespace(ttas=tmp_path, data=tmp_path, cache=tmp_path, outputs=tmp_path)
    )
    PairEmbeddings(["s"], torch.zeros(1, 1), torch.zeros(1, 1)).save(tmp_path / "embeddings/s2a_test.pt")
    for f in ("audio.wav", "speech.wav"):
        (tmp_path / f).touch()
    write_jsonl(
        [dict(sample_id="s", speech_file="speech.wav", audio_file="audio.wav")],
        tmp_path / "manifests/s2a/test.jsonl",
    )
    for name in ("regression", "flow"):
        root = tmp_path / f"generations/{name}_f/S2A/ttas/test"
        files = [f"candidates/s_{i}.wav" for i in range(4)]
        (root / "candidates").mkdir(parents=True)
        for f in files:
            (root / f).write_bytes(f.encode())
        write_jsonl(
            [dict(sample_id="s", model_extra=dict(prior=name, candidate_files=files, chosen=2))],
            root / "manifest.jsonl",
        )
        write_jsonl(
            [
                dict(
                    sample_id="s",
                    prior=name,
                    chosen=0,
                    old_chosen=2,
                    output_file=str(root / files[0]),
                    scores=[1, 0.9, 0.8, 0.5],
                )
            ],
            out / f"{name}_choices.jsonl",
        )
    export_manifests(cfg, out)
    for name in ("regression", "flow"):
        for suffix, j in (("selector", 0), ("f", 2)):
            (row,) = read_jsonl(out / f"manifests/s2a/{name}_{suffix}.jsonl")
            assert row["study"].startswith("selector-test-")
            assert row["output_file"].endswith(f"s_{j}.wav")
            assert (tmp_path / row["output_file"]).read_bytes() == f"candidates/s_{j}.wav".encode()


def test_offline_audioldm_resolves_snapshot_before_tokenizer(tmp_path, monkeypatch):
    from cosynth.pipelines import audioldm

    path = tmp_path / "tokenizer"
    path.mkdir()
    seen = {}
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(audioldm, "try_to_load_from_cache", lambda *args: str(tmp_path / "model_index.json"))

    def tokenizer(model, local_files_only):
        seen["tokenizer"] = model, local_files_only
        return lambda text: {"input_ids": list(range(5))}

    def pipeline(model, **kwargs):
        seen["pipeline"] = model, kwargs["local_files_only"]
        return SimpleNamespace(to=lambda device: SimpleNamespace(set_progress_bar_config=lambda **kw: None))

    monkeypatch.setattr(audioldm.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(audioldm.AudioLDMPipeline, "from_pretrained", pipeline)
    audioldm.load_audioldm("org/model", "cpu")
    assert seen == {"tokenizer": (str(path), True), "pipeline": (str(tmp_path), True)}
