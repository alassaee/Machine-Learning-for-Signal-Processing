"""Speech-to-ambience reranking. No target audio is available at inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from cosynth.models.compat import load_compat
from cosynth.models.prior import RegressionPrior, load_prior

FEATURES = ("compat", "prediction", "transcript", "consensus", "typicality")
VERSION = "s2a_linear_v1"


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def features(speech, candidates, compat, regression):
    """Return one row per candidate, with columns in the order saved in FEATURES."""
    if candidates.ndim != 3 or speech.ndim != 2 or candidates.shape[0] != speech.shape[0]:
        raise ValueError("Expected speech [batch, features] and candidates [batch, k, dim]")
    batch_size, count, dimension = candidates.shape
    if not count or not batch_size or speech.shape[1] < dimension:
        raise ValueError("Empty batch or incompatible speech features")
    # The paired encoder concatenates Whisper states and CLAP text, in that order.
    audio = F.normalize(candidates, dim=-1)
    text = F.normalize(speech[:, -dimension:], dim=-1)
    prediction = regression.sample(speech, n_samples=1)
    typical = F.normalize(regression.target.mean, dim=0)

    speech_embedding = compat.embed_speech(speech)
    audio_embeddings = compat.embed_ambience(audio.reshape(batch_size * count, dimension))
    audio_embeddings = audio_embeddings.reshape(batch_size, count, -1)
    # Exclude each candidate from its own consensus. A single candidate gets zero.
    other_mean = (audio.sum(1, keepdim=True) - audio) / max(count - 1, 1)

    compatibility = (speech_embedding[:, None] * audio_embeddings).sum(-1)
    prediction_match = (prediction * audio).sum(-1)
    transcript_match = (text[:, None] * audio).sum(-1)
    consensus = (other_mean * audio).sum(-1)
    typicality = (audio * typical).sum(-1)
    return torch.stack([compatibility, prediction_match, transcript_match, consensus, typicality], dim=-1)


def fit_weights(x, target, penalty=0.1):
    """Regularized within-utterance regression, equivalent to fitting score differences."""
    if x.ndim != 3 or x.shape[:2] != target.shape or x.shape[1] < 2 or not len(x) or penalty <= 0:
        raise ValueError("Expected nonempty candidate groups, aligned targets and a positive penalty")
    if not torch.isfinite(x).all() or not torch.isfinite(target).all():
        raise ValueError("Non-finite training data")
    x = x.double()
    target = target.double()
    centered = (x - x.mean(1, keepdim=True)).flatten(0, 1)
    centered_target = (target - target.mean(1, keepdim=True)).flatten()
    scale = centered.square().mean(0).sqrt().clamp_min(1e-6)
    standardized = centered / scale

    gram = standardized.T @ standardized
    gram.diagonal().add_(penalty * len(standardized))
    weights = torch.linalg.solve(gram, standardized.T @ centered_target)
    return (weights / scale).float()


class CandidateSelector:
    """Rank candidates for the same utterance by a weighted sum of five features."""

    def __init__(self, compat, regression, weights, development_ids=()):
        self.compat, self.regression = compat, regression
        self.development_ids = frozenset(development_ids)
        self.weights = torch.as_tensor(weights, dtype=torch.float32)
        if (
            self.weights.shape != (len(FEATURES),)
            or not torch.isfinite(self.weights).all()
            or not self.weights.any()
        ):
            raise ValueError("Invalid selector coefficients")

    @torch.no_grad()
    def score_candidates(self, speech, candidates):
        x = features(speech.to(candidates.device), candidates, self.compat, self.regression)
        scores = x @ self.weights.to(x)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite selector scores")
        return scores


def load_selector(path, compat_path, regression_path, device="cpu"):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["version"] != VERSION or tuple(payload["features"]) != FEATURES:
        raise ValueError("Selector version or feature order mismatch")
    ids = payload.get("development_ids")
    if (
        payload.get("split") != "s2a_val"
        or not isinstance(ids, list)
        or not ids
        or not all(isinstance(s, str) and s for s in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected unique validation IDs for the fitted selector")
    for key, source in (("compat", compat_path), ("regression", regression_path)):
        if digest(source) != payload["checkpoint_sha256"][key]:
            raise ValueError(f"Wrong {key} checkpoint for this selector")
    regression = load_prior(regression_path, device)
    if not isinstance(regression, RegressionPrior):
        raise ValueError("Expected a regression checkpoint")
    return CandidateSelector(load_compat(compat_path, device), regression, payload["weights"], ids)
