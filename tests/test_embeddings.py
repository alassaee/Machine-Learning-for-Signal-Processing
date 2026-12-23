import soundfile
import torch

from cosynth.embeddings.cache import build_pair_embeddings, combine_speech_encoders
from cosynth.embeddings.whisper import masked_mean_std


def test_masked_mean_std_ignores_padding():
    states = torch.zeros(2, 4, 3)
    states[0, :2] = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    states[0, 2:] = 100.0
    states[1] = 5.0
    pooled = masked_mean_std(states, torch.tensor([2, 4]))
    assert pooled.shape == (2, 6)
    assert torch.allclose(pooled[0], torch.tensor([2.0, 2.0, 2.0, 1.0, 0.0, 1.0]))
    assert torch.allclose(pooled[1], torch.tensor([5.0, 5.0, 5.0, 0.0, 0.0, 0.0]))


def test_combine_speech_encoders_concatenates_voice_and_words():
    def whisper(waves):
        return torch.ones(len(waves), 4), [f"words {i}" for i in range(len(waves))]

    def embed_text(texts):
        return torch.full((len(texts), 2), 7.0)

    features, transcripts = combine_speech_encoders(whisper, embed_text)([torch.zeros(10)] * 3)
    assert features.shape == (3, 6)
    assert torch.equal(features[:, 4:], torch.full((3, 2), 7.0))
    assert transcripts == ["words 0", "words 1", "words 2"]


def test_build_pair_embeddings_reads_both_files_of_each_pair(tmp_path):
    speech_dir, audio_dir = tmp_path / "speech", tmp_path / "audio"
    speech_dir.mkdir()
    audio_dir.mkdir()
    rows = []
    for i, name in enumerate(["a", "b", "c"]):
        soundfile.write(speech_dir / f"{name}.wav", torch.full((24000,), 0.1 * (i + 1)).numpy(), 24000)
        soundfile.write(audio_dir / f"{name}.wav", torch.full((48000, 2), -0.1 * (i + 1)).numpy(), 24000)
        rows.append({"sample_id": name, "speech_text": f"text {name}"})

    def encode_speech(waves):
        assert all(len(w) == 16000 for w in waves)
        return torch.stack([w.mean().repeat(5) for w in waves]), ["heard" for _ in waves]

    def encode_ambience(waves):
        assert all(len(w) == 32000 for w in waves)
        return torch.stack([w.mean().repeat(3) for w in waves])

    pairs, records = build_pair_embeddings(
        rows, speech_dir, audio_dir, encode_speech, encode_ambience, batch_size=2, log=lambda _: None
    )
    assert pairs.sample_ids == ["a", "b", "c"]
    assert pairs.speech.shape == (3, 5)
    assert pairs.ambience.shape == (3, 3)
    assert torch.allclose(pairs.speech[:, 0], torch.tensor([0.1, 0.2, 0.3]), atol=1e-3)
    assert torch.allclose(pairs.ambience[:, 0], torch.tensor([-0.1, -0.2, -0.3]), atol=1e-3)
    assert records[1] == {"sample_id": "b", "transcript": "heard", "speech_text": "text b"}
