"""Batched log-mels for the local selector pilot, using the existing CLAP model."""

from contextlib import nullcontext
from functools import lru_cache

import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence

from cosynth.embeddings.clap import CLAP_SAMPLE_RATE, CLAP_WINDOW_SECONDS, ClapEmbedder, pooled

_SOURCE_RATE = 16_000
_MAX_SAMPLES = CLAP_SAMPLE_RATE * CLAP_WINDOW_SECONDS


@lru_cache(maxsize=2)
def _resampler(device):
    # Match the float32 CPU kernel used by ClapEmbedder before moving it to the GPU.
    return torchaudio.transforms.Resample(_SOURCE_RATE, CLAP_SAMPLE_RATE, dtype=torch.float32).to(device)


def _clips(waveforms, device):
    resample = _resampler(device)
    factor = CLAP_SAMPLE_RATE // _SOURCE_RATE
    # Keep the right-hand filter support: the baseline truncates *after* resampling.
    limit = _MAX_SAMPLES // factor + resample.width
    batch = pad_sequence([w[:limit].float() for w in waveforms], batch_first=True).to(device)
    # TF32 convolution introduces artificial energy in quiet frequency bands.
    precision = (
        torch.backends.cudnn.flags(enabled=True, allow_tf32=False) if device.type == "cuda" else nullcontext()
    )
    with precision:
        clips = resample(batch)[:, :_MAX_SAMPLES]
    if all(w.numel() * factor >= _MAX_SAMPLES for w in waveforms):
        return clips

    # Repeat complete copies only. Remove convolution tails caused by batch padding.
    padded = clips.new_zeros((len(waveforms), _MAX_SAMPLES))
    for dst, src, w in zip(padded, clips, waveforms):
        n = min(w.numel() * factor, _MAX_SAMPLES)
        copies = _MAX_SAMPLES // n
        dst[: copies * n].view(copies, n).copy_(src[:n])
    return padded


def _features(waveforms, extractor, device):
    clips = _clips(waveforms, device)
    size = extractor.fft_window_size
    window = torch.hann_window(size, device=device, dtype=torch.float64)
    # Transformers uses a float64 FFT and stores the complex spectrum in complex64.
    spectrum = torch.stft(
        clips.double(),
        n_fft=size,
        hop_length=extractor.hop_length,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    ).to(torch.complex64)
    filters = torch.as_tensor(extractor.mel_filters_slaney, device=device, dtype=torch.float32)
    power = spectrum.transpose(1, 2).abs().square_()
    mel = power @ filters
    return mel.clamp_min_(1e-10).log10_().mul_(10).unsqueeze(1)


@torch.inference_mode()
def embed_batch(clap: ClapEmbedder, waveforms: list[torch.Tensor]) -> torch.Tensor:
    """Encode mono 16 kHz clips in input order, returning normalized vectors on clap.device."""
    device = torch.device(clap.device)
    if not waveforms:
        return torch.empty((0, 512), device=device)
    if any(w.ndim != 1 or w.numel() == 0 for w in waveforms):
        raise ValueError("Expected non-empty mono waveforms")
    extractor = getattr(clap, "feature_extractor", None)
    if not (
        getattr(extractor, "truncation", None) == "rand_trunc"
        and getattr(extractor, "padding", None) == "repeatpad"
        and getattr(extractor, "sampling_rate", None) == CLAP_SAMPLE_RATE
        and getattr(extractor, "nb_max_samples", None) == _MAX_SAMPLES
        and getattr(extractor, "mel_filters_slaney", None) is not None
        and hasattr(extractor, "fft_window_size")
        and hasattr(extractor, "hop_length")
        and device.type in ("cpu", "cuda")
    ):
        return clap.embed_audio(waveforms, _SOURCE_RATE)

    with torch.autocast(device_type=device.type, enabled=False):
        features = _features(waveforms, extractor, device)
    # ClapEmbedder already limits every waveform to ten seconds before rand_trunc.
    longer = torch.zeros((len(waveforms), 1), dtype=torch.bool, device=device)
    return pooled(clap.model.get_audio_features(input_features=features, is_longer=longer))
