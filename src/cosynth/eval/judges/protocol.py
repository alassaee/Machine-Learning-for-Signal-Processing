"""Data types shared by every judge backend and the panel runner."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable

from cosynth.eval.scoring.win_rate import PairwiseVerdict

SCORED = "scored"
ABSTAINED = "abstained"
FAILED = "failed"


def checked_record(record: Mapping) -> Mapping:
    """Only an actual numeric grade or an ordered verdict may be called scored."""
    if record["status"] != SCORED:
        return record
    if record["kind"] == "pointwise":
        value = record.get("score")
        valid = isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)
    else:
        valid = (
            record["kind"] == "pairwise"
            and isinstance(record.get("system_first"), bool)
            and record.get("verdict") in tuple(PairwiseVerdict)
        )
    if not valid:
        return {
            **record,
            "status": FAILED,
            "score": None,
            "verdict": None,
            "error": "Invalid score or verdict",
        }
    return record


class ScoreMethod(str, Enum):
    """How a pointwise grade was turned into a number."""

    EXPECTED_GRADE = "expected_grade"  # Σ k p(k) from the judge's own grade-token probabilities
    MEAN_OF_SAMPLES = "mean_of_samples"  # mean of independent sampled grades (APIs without p(k))


@dataclass(frozen=True, slots=True)
class AudioClip:
    role: str
    path: Path


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    """Exact text sent to the judge plus the audio clips, in attachment order."""

    text: str
    clips: tuple[AudioClip, ...]
    version: str

    @property
    def sha256(self) -> str:
        identity = self.text + "\x00" + "\x00".join(f"{c.role}={c.path}" for c in self.clips)
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PointwiseRequest:
    system_id: str
    sample_id: str
    direction: str
    criterion: str
    prompt: RenderedPrompt


@dataclass(frozen=True, slots=True)
class PairwiseRequest:
    system_id: str
    sample_id: str
    direction: str
    criterion: str
    prompt: RenderedPrompt
    system_first: bool


@dataclass(frozen=True, slots=True)
class PointwiseResult:
    score: float | None
    method: ScoreMethod
    status: str
    probs: tuple[float, ...] | None = None
    prob_mass: float | None = None
    samples: tuple[int, ...] = ()
    text_score: int | None = None
    raw_responses: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True, slots=True)
class PairwiseResult:
    verdict: PairwiseVerdict | None
    status: str
    raw_response: str = ""
    error: str | None = None


@runtime_checkable
class JudgeBackend(Protocol):
    """A model that can grade one output and compare two outputs."""

    judge_id: str
    family: str
    model: str

    def score(self, request: PointwiseRequest) -> PointwiseResult: ...

    def compare(self, request: PairwiseRequest) -> PairwiseResult: ...
