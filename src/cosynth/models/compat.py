from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from cosynth.eval.retrieval import recall_among_candidates, recall_at_k
from cosynth.models.layers import Standardizer


def tower(input_dim: int, hidden: int, output_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, output_dim)
    )


class CompatibilityModel(nn.Module):
    def __init__(
        self,
        speech_dim: int,
        ambience_dim: int = 512,
        hidden: int = 512,
        output_dim: int = 256,
        dropout: float = 0.1,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.speech_norm = Standardizer(speech_dim)
        self.ambience_norm = Standardizer(ambience_dim)
        self.speech_tower = tower(speech_dim, hidden, output_dim, dropout)
        self.ambience_tower = tower(ambience_dim, hidden, output_dim, dropout)
        self.log_scale = nn.Parameter(torch.tensor(1 / temperature).log())
        self.register_buffer("calibration", torch.tensor([1.0, 0.0]))

    def fit_normalizers(self, speech: torch.Tensor, ambience: torch.Tensor) -> None:
        self.speech_norm.fit(speech)
        self.ambience_norm.fit(ambience)

    def embed_speech(self, speech: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.speech_tower(self.speech_norm(speech)), dim=-1)

    def embed_ambience(self, ambience: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.ambience_tower(self.ambience_norm(ambience)), dim=-1)

    def similarity(self, speech: torch.Tensor, ambience: torch.Tensor) -> torch.Tensor:
        return (self.embed_speech(speech) * self.embed_ambience(ambience)).sum(dim=-1)

    def score(self, speech: torch.Tensor, ambience: torch.Tensor) -> torch.Tensor:
        weight, bias = self.calibration
        return torch.sigmoid(weight * self.similarity(speech, ambience) + bias)

    def loss(
        self, speech: torch.Tensor, ambience: torch.Tensor, hard_negatives: torch.Tensor | None = None
    ) -> torch.Tensor:
        speech_vectors = self.embed_speech(speech)
        ambience_vectors = self.embed_ambience(ambience)
        scale = self.log_scale.exp().clamp(max=100)
        logits = scale * speech_vectors @ ambience_vectors.T
        targets = torch.arange(len(logits), device=logits.device)
        speech_logits = logits
        if hard_negatives is not None:
            negatives = self.embed_ambience(hard_negatives.flatten(0, 1)).view(*hard_negatives.shape[:2], -1)
            speech_logits = torch.cat(
                [logits, scale * torch.einsum("bd,bkd->bk", speech_vectors, negatives)], dim=1
            )
        return (F.cross_entropy(speech_logits, targets) + F.cross_entropy(logits.T, targets)) / 2

    def fit_calibration(self, speech: torch.Tensor, ambience: torch.Tensor, steps: int = 100) -> None:
        with torch.no_grad():
            positive = self.similarity(speech, ambience)
            negative = self.similarity(speech, ambience.roll(1, dims=0))
        x = torch.cat([positive, negative])
        y = torch.cat([torch.ones_like(positive), torch.zeros_like(negative)])
        params = torch.tensor([1.0, 0.0], device=x.device, requires_grad=True)
        optimizer = torch.optim.LBFGS([params], max_iter=steps)

        def closure():
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(params[0] * x + params[1], y)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.calibration.copy_(params.detach())


def load_compat(path: str | Path, device: str = "cpu") -> CompatibilityModel:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state, c = checkpoint["state_dict"], checkpoint["config"]
    model = CompatibilityModel(
        state["speech_norm.mean"].shape[0],
        state["ambience_norm.mean"].shape[0],
        c["hidden"],
        c["output_dim"],
        c["dropout"],
        c["temperature"],
    )
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def hard_negative_indices(
    ambience: torch.Tensor, k: int, max_similarity: float = 0.95, chunk: int = 2048
) -> torch.Tensor:
    bank = F.normalize(ambience, dim=-1)
    indices = []
    for start in range(0, len(bank), chunk):
        similarity = bank[start : start + chunk] @ bank.T
        rows = torch.arange(len(similarity), device=bank.device)
        similarity[rows, rows + start] = -2.0
        similarity[similarity > max_similarity] = -2.0
        indices.append(similarity.topk(k, dim=1).indices)
    return torch.cat(indices)


@torch.no_grad()
def compat_metrics(
    model: CompatibilityModel, speech: torch.Tensor, ambience: torch.Tensor
) -> dict[str, float]:
    speech_vectors = model.embed_speech(speech)
    ambience_vectors = model.embed_ambience(ambience)
    matched = (speech_vectors * ambience_vectors).sum(dim=-1)
    mismatched = (speech_vectors * ambience_vectors.roll(1, dims=0)).sum(dim=-1)
    return {
        **recall_at_k(speech_vectors, ambience_vectors),
        "R@10_of_100": recall_among_candidates(speech_vectors, ambience_vectors),
        "cos_matched": matched.mean().item(),
        "cos_mismatched": mismatched.mean().item(),
    }
