"""CPU-only agreement checks against the installed Transformers extractor."""

from unittest.mock import Mock

import pytest
import torch
from transformers import ClapFeatureExtractor

from cosynth.embeddings.clap import ClapEmbedder
from scripts.selector_clap import embed_batch


class Probe:
    def get_audio_features(self, input_features, is_longer):
        self.features = input_features
        self.longer = is_longer
        return input_features[:, 0, :8].flatten(1)


@pytest.mark.parametrize("mixed", [False, True], ids=["full-length", "mixed"])
def test_embed_batch_matches_standard_features(mixed):
    clap = ClapEmbedder.__new__(ClapEmbedder)
    clap.device = "cpu"
    clap.feature_extractor = ClapFeatureExtractor(truncation="rand_trunc", padding="repeatpad")
    clap.model = Probe()
    rng = torch.Generator().manual_seed(789)
    clips = [torch.randn(n, generator=rng) * 0.08 for n in (160000, 160321)]
    if mixed:
        clips.extend(torch.randn(n, generator=rng) * 0.08 for n in (7799, 115002))
        clips.extend([torch.zeros(4000), 0.2 * torch.sin(440 * torch.arange(160000) * (torch.pi / 8000))])

    expected = clap.embed_audio(clips, 16000)
    features, longer = clap.model.features, clap.model.longer
    clap.embed_audio = Mock(side_effect=AssertionError("Unexpected fallback"))
    actual = embed_batch(clap, clips)
    assert actual.shape == (len(clips), 512)
    torch.testing.assert_close(clap.model.longer, longer)
    error = (clap.model.features - features).abs()
    print(
        f"mean dB {error.mean():.6g}, max dB {error.max():.6g}, max vector error {(actual - expected).abs().max():.6g}"
    )
    assert error.mean() < 1e-4
    assert error.max() < 0.01
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(actual.norm(dim=-1), torch.ones(len(clips)))


@pytest.mark.parametrize(
    "options", [{"truncation": "fusion"}, {"truncation": "rand_trunc", "padding": "repeat"}]
)
def test_unsupported_mode_falls_back(options):
    clap = Mock(device="cpu", feature_extractor=ClapFeatureExtractor(**options))
    clips = [torch.zeros(100)]
    assert embed_batch(clap, clips) is clap.embed_audio.return_value
    clap.embed_audio.assert_called_once_with(clips, 16000)


def test_empty_batch_and_invalid_audio():
    clap = Mock(device="cpu")
    assert embed_batch(clap, []).shape == (0, 512)
    for bad in [torch.empty(0), torch.zeros((2, 20))]:
        with pytest.raises(ValueError):
            embed_batch(clap, [bad])
