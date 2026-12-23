"""Gemini audio judge over the ``generateContent`` REST endpoint."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from cosynth.eval.judges.api_base import HttpCall, SampledApiJudge, wav_base64
from cosynth.eval.judges.protocol import RenderedPrompt

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiJudge(SampledApiJudge):
    family = "gemini"
    endpoint = "gemini.generateContent"

    def __init__(
        self,
        model: str,
        *,
        judge_id: str = "gemini",
        api_key: str | None = None,
        thinking_budget: int | None = None,
        **kwargs: Any,
    ):
        super().__init__(judge_id, model, **kwargs)
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.thinking_budget = thinking_budget

    def build_call(self, prompt: RenderedPrompt, *, temperature: float) -> HttpCall:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        parts: list[dict[str, Any]] = [{"text": prompt.text}]
        for index, clip in enumerate(prompt.clips, start=1):
            parts.append({"text": f"Clip {index}:"})
            parts.append({"inlineData": {"mimeType": "audio/wav", "data": wav_base64(clip.path)}})
        generation_config: dict[str, Any] = {"maxOutputTokens": self.max_output_tokens}
        # Gemini 3+ does not accept candidateCount and manages sampling internally.
        if not self.model.startswith("gemini-3"):
            generation_config.update(temperature=temperature, candidateCount=1)
        if self.thinking_budget is not None:
            generation_config["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}
        return HttpCall(
            url=GEMINI_URL.format(model=self.model),
            headers={"x-goog-api-key": self.api_key},
            payload={"contents": [{"role": "user", "parts": parts}], "generationConfig": generation_config},
        )

    def extract_text(self, response: Mapping[str, Any]) -> str:
        candidates = response.get("candidates") or []
        if not candidates:
            reason = (response.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise ValueError(f"Gemini returned no candidates ({reason})")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text.strip():
            raise ValueError(f"Gemini returned empty text (finishReason={candidates[0].get('finishReason')})")
        return text.strip()
