from collections.abc import Callable
from dataclasses import dataclass

import torch

Renderer = Callable[[torch.Tensor, list[int]], list[torch.Tensor]]
AudioEmbedder = Callable[[list[torch.Tensor]], torch.Tensor]


def pcm16_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Match soundfile's float-to-PCM16 write followed by read, without disk I/O."""
    return torch.floor(waveform.float() * 32768).clamp(-32768, 32767) / 32768


@dataclass
class Generation:
    waveforms: list[torch.Tensor]
    embeddings: torch.Tensor
    scores: torch.Tensor
    chosen: int

    @property
    def best_waveform(self) -> torch.Tensor:
        return self.waveforms[self.chosen]

    @property
    def best_embedding(self) -> torch.Tensor:
        return self.embeddings[self.chosen]


class SpeechToAmbience:
    def __init__(
        self,
        render: Renderer,
        embed_audio: AudioEmbedder,
        prior=None,
        compat=None,
        n_candidates: int = 4,
        prior_options: dict | None = None,
        selector=None,
    ):
        if selector is not None and compat is not None:
            raise ValueError("Provide a grouped selector or a compatibility model, not both")
        self.selector = selector
        self.render = render
        self.embed_audio = embed_audio
        self.prior = prior
        self.compat = compat
        self.n_candidates = n_candidates
        self.prior_options = prior_options or {}

    def _score_candidates(self, speech: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        batch_size, count, _ = embeddings.shape
        if self.selector is not None:
            scores = self.selector.score_candidates(speech, embeddings)
            if scores.shape != (batch_size, count) or not torch.isfinite(scores).all():
                raise ValueError("Expected a finite selector score for each candidate")
            return scores
        if self.compat is None:
            return torch.zeros(batch_size, count, device=embeddings.device)

        repeated = speech.repeat_interleave(count, dim=0).to(embeddings.device)
        scores = self.compat.score(repeated, embeddings.reshape(batch_size * count, -1))
        return scores.view(batch_size, count)

    @torch.no_grad()
    def __call__(
        self, speech: torch.Tensor, vectors: torch.Tensor | None = None, seed: int = 0
    ) -> list[Generation]:
        if vectors is None:
            vectors = self.prior.sample(speech, n_samples=self.n_candidates, **self.prior_options)

        batch_size, count, dimension = vectors.shape
        seeds = [seed + i for i in range(batch_size * count)]
        waveforms = self.render(vectors.reshape(batch_size * count, dimension), seeds)
        embeddings = self.embed_audio(waveforms).view(batch_size, count, -1)
        scores = self._score_candidates(speech, embeddings)
        chosen = scores.argmax(dim=1).tolist()
        return [
            Generation(waveforms[i * count : (i + 1) * count], embeddings[i], scores[i], chosen[i])
            for i in range(batch_size)
        ]
