import json

import soundfile
import torch
import torch.nn.functional as F

from cosynth.data.manifests import read_jsonl
from cosynth.models.compat import CompatibilityModel, load_compat
from cosynth.models.prior import FlowPrior, NearestNeighborPrior, load_prior
from cosynth.pipelines.outputs import GenerationWriter
from cosynth.pipelines.s2a import SpeechToAmbience

DIM = 8


def render(vectors, seeds):
    return [torch.cat([v, torch.full((4,), float(s))]) for v, s in zip(vectors, seeds)]


def embed_audio(waveforms):
    return F.normalize(torch.stack([w[:DIM] for w in waveforms]), dim=-1)


class FirstComponentJudge:
    def score(self, speech, ambience):
        return ambience[:, 0]


def test_without_compat_the_first_candidate_is_kept():
    torch.manual_seed(0)
    train_speech, train_ambience = torch.randn(20, 6), F.normalize(torch.randn(20, DIM), dim=-1)
    generate = SpeechToAmbience(
        render, embed_audio, NearestNeighborPrior(train_speech, train_ambience), n_candidates=3
    )
    results = generate(train_speech[:2], seed=10)
    assert len(results) == 2
    assert all(r.chosen == 0 and len(r.waveforms) == 3 for r in results)
    assert [float(w[-1]) for w in results[1].waveforms] == [13.0, 14.0, 15.0]


def test_compat_picks_the_highest_scoring_candidate():
    vectors = F.normalize(
        torch.tensor([[[0.1] + [1.0] * (DIM - 1), [0.9] + [0.1] * (DIM - 1), [0.5] * DIM]]), dim=-1
    )
    generate = SpeechToAmbience(render, embed_audio, compat=FirstComponentJudge(), n_candidates=3)
    result = generate(torch.zeros(1, 6), vectors=vectors)[0]
    assert result.chosen == 1
    assert torch.allclose(result.best_embedding, embed_audio([result.best_waveform])[0])


def test_writer_follows_the_paper_output_format(tmp_path):
    writer = GenerationWriter(
        tmp_path,
        model="flow_f",
        task="S2A",
        dataset="ttas",
        split="test",
        split_file="data/manifests/s2a/test.jsonl",
        sample_rate=16000,
    )
    writer.add(
        row_index=7,
        sample_id="abc",
        prompt_field="speech_file",
        prompt="speech/abc.wav",
        waveform=torch.zeros(1600),
        candidates=[torch.zeros(1600), torch.ones(1600) * 0.1],
        extra={"chosen": 1},
    )
    writer.close({"cos_to_reference": 0.5})
    record = read_jsonl(tmp_path / "manifest.jsonl")[0]
    expected = {
        "model",
        "task",
        "dataset",
        "split",
        "split_file",
        "prompt_field",
        "row_index",
        "sample_id",
        "prompt",
        "output_file",
        "sample_rate",
        "source",
        "model_extra",
    }
    assert expected <= set(record)
    assert record["output_file"] == "audio/abc.wav"
    assert soundfile.info(tmp_path / "audio" / "abc.wav").samplerate == 16000
    assert record["model_extra"]["candidate_files"] == ["candidates/abc_0.wav", "candidates/abc_1.wav"]
    assert json.loads((tmp_path / "summary.json").read_text())["count"] == 1


def test_writer_saves_each_record_at_once_and_resumes(tmp_path):
    options = {
        "model": "m",
        "task": "A2S",
        "dataset": "ttas",
        "split": "test",
        "split_file": "x.jsonl",
        "sample_rate": 16000,
    }
    writer = GenerationWriter(tmp_path, **options)
    for sample_id in ("a", "b"):
        writer.add(
            row_index=0, sample_id=sample_id, prompt_field="audio_file", prompt="p", waveform=torch.zeros(160)
        )
    assert [r["sample_id"] for r in read_jsonl(tmp_path / "manifest.jsonl")] == ["a", "b"]
    resumed = GenerationWriter(tmp_path, **options, resume=True)
    assert resumed.done == {"a", "b"}
    resumed.add(row_index=0, sample_id="c", prompt_field="audio_file", prompt="p", waveform=torch.zeros(160))
    resumed.close()
    assert [r["sample_id"] for r in read_jsonl(tmp_path / "manifest.jsonl")] == ["a", "b", "c"]
    assert GenerationWriter(tmp_path, **options).done == set()
    assert read_jsonl(tmp_path / "manifest.jsonl") == []


def test_saved_models_reload_identically(tmp_path):
    torch.manual_seed(0)
    speech, ambience = torch.randn(64, 6), F.normalize(torch.randn(64, DIM), dim=-1)
    prior = FlowPrior(6, DIM, hidden=16, blocks=1, time_dim=8, dropout=0.0, condition_dropout=0.0)
    prior.fit_normalizers(speech, ambience)
    config = {
        "hidden": 16,
        "blocks": 1,
        "time_dim": 8,
        "dropout": 0.0,
        "condition_dropout": 0.0,
        "regression_hidden": 16,
        "regression_blocks": 1,
    }
    torch.save({"kind": "flow", "config": config, "state_dict": prior.state_dict()}, tmp_path / "prior.pt")
    reloaded = load_prior(tmp_path / "prior.pt")
    x, t = torch.randn(3, DIM), torch.rand(3)
    prior.eval()
    assert torch.allclose(prior.velocity(x, t, speech[:3]), reloaded.velocity(x, t, speech[:3]))

    compat = CompatibilityModel(6, DIM, hidden=16, output_dim=4, dropout=0.0)
    compat.fit_normalizers(speech, ambience)
    torch.save(
        {
            "config": {"hidden": 16, "output_dim": 4, "dropout": 0.0, "temperature": 0.07},
            "state_dict": compat.state_dict(),
        },
        tmp_path / "f.pt",
    )
    compat.eval()
    assert torch.allclose(
        compat.score(speech, ambience), load_compat(tmp_path / "f.pt").score(speech, ambience)
    )
