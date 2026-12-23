"""OpenAI audio-input judge over the Chat Completions endpoint."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from cosynth.eval.judges.api_base import HttpCall, SampledApiJudge, wav_base64
from cosynth.eval.judges.protocol import RenderedPrompt

OPENAI_URL = "https://api.openai.com/v1/chat/completions"


class OpenAIAudioJudge(SampledApiJudge):
    family = "openai"
    endpoint = "openai.chat.completions"

    def __init__(
        self, model: str, *, judge_id: str = "openai_audio", api_key: str | None = None, **kwargs: Any
    ):
        super().__init__(judge_id, model, **kwargs)
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")

    def build_call(self, prompt: RenderedPrompt, *, temperature: float) -> HttpCall:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt.text}]
        for index, clip in enumerate(prompt.clips, start=1):
            content.append({"type": "text", "text": f"Clip {index}:"})
            content.append(
                {"type": "input_audio", "input_audio": {"data": wav_base64(clip.path), "format": "wav"}}
            )
        return HttpCall(
            url=OPENAI_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload={
                "model": self.model,
                "modalities": ["text"],
                "temperature": temperature,
                "max_completion_tokens": self.max_output_tokens,
                "messages": [{"role": "user", "content": content}],
            },
        )

    def extract_text(self, response: Mapping[str, Any]) -> str:
        choices = response.get("choices") or []
        if not choices:
            raise ValueError("OpenAI returned no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"OpenAI returned empty content (finish_reason={choices[0].get('finish_reason')})"
            )
        return content.strip()
