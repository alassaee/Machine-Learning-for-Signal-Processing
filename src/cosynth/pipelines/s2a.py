from collections.abc import Callable
from dataclasses import dataclass

import torch

Renderer = Callable[[torch.Tensor, list[int]], list[torch.Tensor]]
AudioEmbedder = Callable[[list[torch.Tensor]], torch.Tensor]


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
    ):
        self.render = render
        self.embed_audio = embed_audio
        self.prior = prior
        self.compat = compat
        self.n_candidates = n_candidates
        self.prior_options = prior_options or {}

    @torch.no_grad()
    def __call__(self, speech: torch.Tensor, vectors: torch.Tensor | None = None, seed: int = 0) -> list[Generation]:
        if vectors is None:
            vectors = self.prior.sample(speech, n_samples=self.n_candidates, **self.prior_options)
        batch, n, dim = vectors.shape
        waveforms = self.render(vectors.reshape(batch * n, dim), [seed + i for i in range(batch * n)])
        embeddings = self.embed_audio(waveforms).view(batch, n, -1)
        if self.compat is None:
            scores = torch.zeros(batch, n, device=embeddings.device)
        else:
            repeated = speech.repeat_interleave(n, dim=0).to(embeddings.device)
            scores = self.compat.score(repeated, embeddings.reshape(batch * n, -1)).view(batch, n)
        chosen = scores.argmax(dim=1).tolist()
        return [
            Generation(waveforms[b * n : (b + 1) * n], embeddings[b], scores[b], chosen[b])
            for b in range(batch)
        ]
