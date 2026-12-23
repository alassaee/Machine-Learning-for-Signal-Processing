from pathlib import Path

import soundfile
import torch
import torchaudio


def load_mono(path: str | Path, sample_rate: int) -> torch.Tensor:
    data, source_rate = soundfile.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data).mean(dim=1)
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    return waveform
