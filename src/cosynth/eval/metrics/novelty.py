"""Novelty: how far each generated clip is from its nearest training clip.

FAD/KAD reward matching the reference distribution, which a model can do by reproducing
training clips. The nearest-neighbour cosine distance in CLAP embedding space flags that:
a distance near 0 means the output is (close to) a copy of some training clip.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class NearestNeighbours:
    distance: np.ndarray  # cosine distance 1 - cos, shape (n_generated,)
    index: np.ndarray  # index into the training bank, shape (n_generated,)


def nearest_neighbour_distance(
    generated: np.ndarray,
    bank: np.ndarray,
    *,
    chunk_size: int = 4096,
) -> NearestNeighbours:
    """Exact cosine nearest neighbour of each generated embedding in ``bank``."""
    g = _unit_rows(np.asarray(generated, dtype=np.float32), "generated")
    b = _unit_rows(np.asarray(bank, dtype=np.float32), "bank")
    if g.shape[1] != b.shape[1]:
        raise ValueError(f"embedding sizes differ: {g.shape[1]} vs {b.shape[1]}")
    best = np.full(g.shape[0], -np.inf, dtype=np.float32)
    arg = np.zeros(g.shape[0], dtype=np.int64)
    for start in range(0, b.shape[0], chunk_size):
        sims = g @ b[start : start + chunk_size].T
        local = sims.argmax(axis=1)
        values = sims[np.arange(g.shape[0]), local]
        better = values > best
        best[better] = values[better]
        arg[better] = local[better] + start
    return NearestNeighbours(distance=np.clip(1.0 - best.astype(np.float64), 0.0, 2.0), index=arg)


def copy_rate(distance: np.ndarray, *, threshold: float) -> float:
    """Share of outputs closer than ``threshold`` to some training clip."""
    d = np.asarray(distance, dtype=np.float64).reshape(-1)
    if d.size == 0:
        raise ValueError("distance must be non-empty")
    return float(np.mean(d < threshold))


def _unit_rows(x: np.ndarray, name: str) -> np.ndarray:
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError(f"{name} contains a zero vector")
    return x / norms


class ClapAudioEmbedder:
    """CLAP audio embeddings (``laion/clap-htsat-unfused``); needs torch + transformers."""

    sample_rate = 48_000

    def __init__(self, model_id: str = "laion/clap-htsat-unfused", *, device: str = "cpu", batch_size: int = 16):
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._processor = None

    def embed_files(self, paths: Sequence[str | Path]) -> np.ndarray:
        import librosa
        import torch
        from transformers import ClapModel, ClapProcessor

        if self._model is None:
            self._processor = ClapProcessor.from_pretrained(self.model_id)
            self._model = ClapModel.from_pretrained(self.model_id).to(self.device).eval()
        out = []
        for start in range(0, len(paths), self.batch_size):
            batch = [librosa.load(str(p), sr=self.sample_rate, mono=True)[0] for p in paths[start : start + self.batch_size]]
            inputs = self._processor(audios=batch, sampling_rate=self.sample_rate, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                out.append(self._model.get_audio_features(**inputs).float().cpu().numpy())
        return np.concatenate(out, axis=0)
