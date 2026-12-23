"""Synthetic judge with a known latent truth, for testing the panel machinery.

Each (system, sample) has a latent quality. The judge reports
``offset + scale * quality + noise`` clipped to [1, 5], prefers the higher-quality
output in pairwise trials with probability ``sigmoid((q_first - q_second) / temp + bias)``,
and can abstain. Randomness is keyed by the request, so results do not depend on the
order in which requests are processed.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM, EvalItem
from cosynth.eval.judges.protocol import (
    ABSTAINED,
    SCORED,
    AudioClip,
    PairwiseRequest,
    PairwiseResult,
    PointwiseRequest,
    PointwiseResult,
    RenderedPrompt,
    ScoreMethod,
)
from cosynth.eval.scoring.win_rate import PairwiseVerdict

Quality = Mapping[tuple[str, str], float] | Callable[[str, str, str], float]


class SyntheticPrompts:
    """Exercise request ordering without a SpeechAudioLM checkout or any API."""

    def pointwise(self, item: EvalItem, criterion: str) -> RenderedPrompt:
        clips = (AudioClip("input", item.input_audio), AudioClip("output", item.generated_audio))
        return RenderedPrompt(f"Synthetic {criterion}", clips, "synthetic")

    def pairwise(
        self, *, direction: str, criterion: str, context: Path, output_a: Path, output_b: Path
    ) -> RenderedPrompt:
        clips = (
            AudioClip("input", context),
            AudioClip("output_a", output_a),
            AudioClip("output_b", output_b),
        )
        return RenderedPrompt(f"Synthetic {criterion}", clips, "synthetic")


class SyntheticJudge:
    def __init__(
        self,
        judge_id: str,
        quality: Quality,
        *,
        family: str = "synthetic",
        offset: float = 3.0,
        scale: float = 1.0,
        noise_sd: float = 0.3,
        position_bias: float = 0.0,
        pairwise_temperature: float = 0.5,
        tie_band: float = 0.0,
        abstain_rate: float = 0.0,
        seed: int = 0,
    ):
        self.judge_id = judge_id
        self.family = family
        self.model = f"synthetic/{judge_id}"
        self._quality = quality
        self.offset = offset
        self.scale = scale
        self.noise_sd = noise_sd
        self.position_bias = position_bias
        self.pairwise_temperature = pairwise_temperature
        self.tie_band = tie_band
        self.abstain_rate = abstain_rate
        self.seed = seed

    def quality(self, system_id: str, sample_id: str, criterion: str) -> float:
        if callable(self._quality):
            return float(self._quality(system_id, sample_id, criterion))
        return float(self._quality[(system_id, sample_id)])

    def score(self, request: PointwiseRequest) -> PointwiseResult:
        rng = self._rng("score", request.system_id, request.sample_id, request.criterion)
        if rng.random() < self.abstain_rate:
            return PointwiseResult(
                None, ScoreMethod.EXPECTED_GRADE, ABSTAINED, raw_responses=("Feedback: n/a [RESULT] N/A",)
            )
        q = self.quality(request.system_id, request.sample_id, request.criterion)
        value = float(np.clip(self.offset + self.scale * q + rng.normal(0.0, self.noise_sd), 1.0, 5.0))
        return PointwiseResult(value, ScoreMethod.EXPECTED_GRADE, SCORED, text_score=int(round(value)))

    def compare(self, request: PairwiseRequest) -> PairwiseResult:
        rng = self._rng(
            "compare", request.system_id, request.sample_id, request.criterion, str(request.system_first)
        )
        q_sys = self.quality(request.system_id, request.sample_id, request.criterion)
        q_ref = self.quality(GROUND_TRUTH_SYSTEM, request.sample_id, request.criterion)
        q_first, q_second = (q_sys, q_ref) if request.system_first else (q_ref, q_sys)
        diff = q_first - q_second
        if self.tie_band > 0 and abs(diff) <= self.tie_band:
            verdict = PairwiseVerdict.TIE
        else:
            p_first = 1.0 / (1.0 + math.exp(-(diff / self.pairwise_temperature + self.position_bias)))
            verdict = PairwiseVerdict.FIRST if rng.random() < p_first else PairwiseVerdict.SECOND
        letter = {PairwiseVerdict.FIRST: "A", PairwiseVerdict.SECOND: "B", PairwiseVerdict.TIE: "TIE"}[
            verdict
        ]
        return PairwiseResult(verdict, SCORED, raw_response=f"Feedback: synthetic. [RESULT] {letter}")

    def _rng(self, *parts: str) -> np.random.Generator:
        key = "\x00".join((self.judge_id, str(self.seed), *parts)).encode("utf-8")
        return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
