from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from cosynth.models.layers import ResidualBlock, Standardizer, timestep_embedding


class NearestNeighborPrior:
    def __init__(self, speech: torch.Tensor, ambience: torch.Tensor):
        self.condition = Standardizer(speech.shape[1]).fit(speech)
        self.keys = F.normalize(self.condition(speech), dim=-1)
        self.values = F.normalize(ambience, dim=-1)

    def to(self, device: str | torch.device) -> "NearestNeighborPrior":
        self.condition.to(device)
        self.keys, self.values = self.keys.to(device), self.values.to(device)
        return self

    @torch.no_grad()
    def sample(self, condition: torch.Tensor, n_samples: int = 1, **_) -> torch.Tensor:
        queries = F.normalize(self.condition(condition), dim=-1)
        return self.values[(queries @ self.keys.T).topk(n_samples, dim=1).indices]


class RegressionPrior(nn.Module):
    def __init__(
        self,
        condition_dim: int,
        embed_dim: int = 512,
        hidden: int = 1024,
        blocks: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.condition = Standardizer(condition_dim)
        self.target = Standardizer(embed_dim)
        self.input = nn.Linear(condition_dim, hidden)
        self.blocks = nn.ModuleList(ResidualBlock(hidden, dropout) for _ in range(blocks))
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, embed_dim))

    def fit_normalizers(self, speech: torch.Tensor, ambience: torch.Tensor) -> None:
        self.condition.fit(speech)
        self.target.fit(ambience)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        h = self.input(self.condition(condition))
        for block in self.blocks:
            h = block(h)
        return self.output(h)

    def loss(self, condition: torch.Tensor, ambience: torch.Tensor) -> torch.Tensor:
        predicted = self(condition)
        cosine = F.cosine_similarity(self.target.inverse(predicted), ambience, dim=-1)
        return F.mse_loss(predicted, self.target(ambience)) + (1 - cosine).mean()

    @torch.no_grad()
    def sample(self, condition: torch.Tensor, n_samples: int = 1, **_) -> torch.Tensor:
        vector = F.normalize(self.target.inverse(self(condition)), dim=-1)
        return vector.unsqueeze(1).expand(-1, n_samples, -1)


class FlowPrior(nn.Module):
    def __init__(
        self,
        condition_dim: int,
        embed_dim: int = 512,
        hidden: int = 768,
        blocks: int = 6,
        time_dim: int = 128,
        dropout: float = 0.1,
        condition_dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.time_dim = time_dim
        self.condition_dropout = condition_dropout
        self.condition = Standardizer(condition_dim)
        self.target = Standardizer(embed_dim)
        self.input = nn.Linear(embed_dim, hidden)
        self.time = nn.Sequential(nn.Linear(time_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.context = nn.Linear(condition_dim, hidden)
        self.blocks = nn.ModuleList(ResidualBlock(hidden, dropout) for _ in range(blocks))
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, embed_dim))

    def fit_normalizers(self, speech: torch.Tensor, ambience: torch.Tensor) -> None:
        self.condition.fit(speech)
        self.target.fit(ambience)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        context = self.time(timestep_embedding(t, self.time_dim)) + self.context(condition)
        h = self.input(x)
        for block in self.blocks:
            h = block(h, context)
        return self.output(h)

    def loss(self, condition: torch.Tensor, ambience: torch.Tensor) -> torch.Tensor:
        target = self.target(ambience)
        noise = torch.randn_like(target)
        t = torch.rand(len(target), device=target.device)
        mixed = (1 - t[:, None]) * noise + t[:, None] * target
        context = self.condition(condition)
        if self.training and self.condition_dropout > 0:
            context = context * (torch.rand(len(context), 1, device=context.device) >= self.condition_dropout)
        return F.mse_loss(self.velocity(mixed, t, context), target - noise)

    @torch.no_grad()
    def sample(
        self,
        condition: torch.Tensor,
        n_samples: int = 4,
        steps: int = 50,
        guidance: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        context = self.condition(condition).repeat_interleave(n_samples, dim=0)
        x = torch.randn(len(context), self.embed_dim, device=context.device, generator=generator)
        null = torch.zeros_like(context)
        for step in range(steps):
            t = torch.full((len(x),), step / steps, device=x.device)
            v = self.velocity(x, t, context)
            if guidance != 1.0:
                v_null = self.velocity(x, t, null)
                v = v_null + guidance * (v - v_null)
            x = x + v / steps
        return F.normalize(self.target.inverse(x), dim=-1).view(len(condition), n_samples, -1)


def build_prior(kind: str, condition_dim: int, embed_dim: int, cfg) -> nn.Module:
    if kind == "regression":
        return RegressionPrior(
            condition_dim, embed_dim, cfg.regression_hidden, cfg.regression_blocks, cfg.dropout
        )
    if kind == "flow":
        return FlowPrior(
            condition_dim, embed_dim, cfg.hidden, cfg.blocks, cfg.time_dim, cfg.dropout, cfg.condition_dropout
        )
    raise ValueError(f"unknown prior kind: {kind}")


def load_prior(path: str | Path, device: str = "cpu") -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    condition_dim, embed_dim = state["condition.mean"].shape[0], state["target.mean"].shape[0]
    model = build_prior(checkpoint["kind"], condition_dim, embed_dim, OmegaConf.create(checkpoint["config"]))
    model.load_state_dict(state)
    return model.to(device).eval()
