"""Hosted judges with a fake HTTP transport: payloads, sampling, retries, cache."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest

from cosynth.eval.judges.api_base import HttpError, ResponseCache, post_with_retries
from cosynth.eval.judges.gemini import GeminiJudge
from cosynth.eval.judges.openai_audio import OpenAIAudioJudge
from cosynth.eval.judges.protocol import (
    ABSTAINED,
    FAILED,
    SCORED,
    AudioClip,
    PairwiseRequest,
    PointwiseRequest,
    RenderedPrompt,
    ScoreMethod,
)
from cosynth.eval.scoring.win_rate import PairwiseVerdict
from tests.eval.conftest import write_wav


class FakeTransport:
    """Returns scripted responses; ``responder(payload)`` builds each answer."""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[tuple[str, dict, dict]] = []

    def post_json(self, url, headers, payload, timeout):
        self.calls.append((url, dict(headers), payload))
        result = self.responder(payload)
        if isinstance(result, Exception):
            raise result
        return result


def gemini_reply(text: str) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}


def openai_reply(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def scripted(texts, wrap):
    queue = list(texts)

    def respond(_payload):
        item = queue.pop(0)
        return item if isinstance(item, Exception) else wrap(item)

    return respond


@pytest.fixture
def clips(tmp_path):
    context = write_wav(tmp_path / "context.wav", value=10)
    output = write_wav(tmp_path / "output.wav", value=20)
    return context, output


def point_request(context: Path, output: Path) -> PointwiseRequest:
    prompt = RenderedPrompt(
        "Grade it.", (AudioClip("input_audio", context), AudioClip("generated", output)), "v"
    )
    return PointwiseRequest("sys", "s1", "s2a", "scenario_plausibility", prompt)


def test_gemini_payload_layout(clips):
    context, output = clips
    transport = FakeTransport(lambda p: gemini_reply("Feedback: ok [RESULT] 4"))
    judge = GeminiJudge("gemini-test", api_key="k", transport=transport, n_samples=1)
    judge.score(point_request(context, output))
    url, headers, payload = transport.calls[0]
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    assert headers == {"x-goog-api-key": "k"}
    parts = payload["contents"][0]["parts"]
    assert parts[0] == {"text": "Grade it."}
    assert parts[1] == {"text": "Clip 1:"}
    assert parts[3] == {"text": "Clip 2:"}
    assert base64.b64decode(parts[2]["inlineData"]["data"]) == context.read_bytes()
    assert base64.b64decode(parts[4]["inlineData"]["data"]) == output.read_bytes()
    assert payload["generationConfig"]["temperature"] == 1.0
    assert "thinkingConfig" not in payload["generationConfig"]


def test_openai_payload_layout(clips):
    context, output = clips
    transport = FakeTransport(lambda p: openai_reply("Feedback: ok [RESULT] 2"))
    judge = OpenAIAudioJudge("gpt-audio-test", api_key="k", transport=transport, n_samples=1)
    result = judge.score(point_request(context, output))
    assert result.score == 2.0
    url, headers, payload = transport.calls[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers == {"Authorization": "Bearer k"}
    assert payload["model"] == "gpt-audio-test" and payload["modalities"] == ["text"]
    content = payload["messages"][0]["content"]
    assert [c["type"] for c in content] == ["text", "text", "input_audio", "text", "input_audio"]
    assert base64.b64decode(content[4]["input_audio"]["data"]) == output.read_bytes()
    assert content[4]["input_audio"]["format"] == "wav"


def test_mean_of_five_samples(clips):
    transport = FakeTransport(scripted([f"Feedback: f [RESULT] {k}" for k in (4, 5, 3, 4, 4)], gemini_reply))
    judge = GeminiJudge("g", api_key="k", transport=transport)
    result = judge.score(point_request(*clips))
    assert result.status == SCORED and result.method is ScoreMethod.MEAN_OF_SAMPLES
    assert result.samples == (4, 5, 3, 4, 4)
    assert result.score == pytest.approx(4.0)
    assert len(transport.calls) == 5


def test_sample_mean_estimates_expected_grade(clips):
    """Mean of 5 draws at T=1 is unbiased for Σ k p(k), with variance Var(k)/5."""
    p = np.array([0.05, 0.15, 0.4, 0.3, 0.1])
    grades = np.arange(1, 6)
    truth, var = float(grades @ p), float(((grades - grades @ p) ** 2) @ p)
    rng = np.random.default_rng(0)
    transport = FakeTransport(lambda payload: gemini_reply(f"Feedback: f [RESULT] {rng.choice(grades, p=p)}"))
    judge = GeminiJudge("g", api_key="k", transport=transport)
    scores = np.array([judge.score(point_request(*clips)).score for _ in range(800)])
    assert scores.mean() == pytest.approx(truth, abs=4 * np.sqrt(var / 5 / 800))
    assert scores.var() == pytest.approx(var / 5, rel=0.2)


def test_invalid_sample_is_replaced_by_an_extra_draw(clips):
    texts = [
        "Feedback: f [RESULT] 4",
        "no marker",
        "Feedback: f [RESULT] 5",
        "Feedback: f [RESULT] 3",
        "Feedback: f [RESULT] 4",
        "Feedback: f [RESULT] 2",
    ]
    judge = OpenAIAudioJudge("o", api_key="k", transport=FakeTransport(scripted(texts, openai_reply)))
    result = judge.score(point_request(*clips))
    assert result.samples == (4, 5, 3, 4, 2)
    assert len(result.raw_responses) == 6


def test_too_many_invalid_samples_fail(clips):
    judge = OpenAIAudioJudge("o", api_key="k", transport=FakeTransport(lambda p: openai_reply("rambling")))
    result = judge.score(point_request(*clips))
    assert result.status == FAILED and result.score is None
    assert len(result.raw_responses) == 5 + 3


def test_majority_abstention(clips):
    texts = ["Feedback: f [RESULT] N/A"] * 3 + ["Feedback: f [RESULT] 4"] * 5
    judge = GeminiJudge("g", api_key="k", transport=FakeTransport(scripted(texts, gemini_reply)))
    assert judge.score(point_request(*clips)).status == ABSTAINED


def test_retry_on_rate_limit_then_succeed():
    waits = []
    replies = [HttpError(429, "slow down"), HttpError(503, "busy"), {"ok": True}]
    transport = FakeTransport(lambda p: replies.pop(0))
    assert post_with_retries(transport, "u", {}, {}, sleep=waits.append) == {"ok": True}
    assert waits == [2.0, 4.0]


def test_client_error_is_not_retried(clips):
    waits = []
    transport = FakeTransport(lambda p: HttpError(400, "bad request"))
    with pytest.raises(HttpError):
        post_with_retries(transport, "u", {}, {}, sleep=waits.append)
    assert waits == [] and len(transport.calls) == 1
    judge = GeminiJudge(
        "g", api_key="k", transport=FakeTransport(lambda p: HttpError(400, "bad")), sleep=waits.append
    )
    result = judge.score(point_request(*clips))
    assert result.status == FAILED and "400" in result.error


def test_missing_api_key_fails_cleanly(clips, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    judge = GeminiJudge("g", transport=FakeTransport(lambda p: gemini_reply("x")))
    result = judge.score(point_request(*clips))
    assert result.status == FAILED and "GEMINI_API_KEY" in result.error


def test_cache_avoids_repeat_calls_and_tracks_audio_content(clips, tmp_path):
    cache = ResponseCache(tmp_path / "cache")

    def reply(_payload):
        return gemini_reply("Feedback: f [RESULT] 3")

    first = GeminiJudge("g", api_key="k", cache=cache, transport=FakeTransport(reply))
    first.score(point_request(*clips))
    assert first.http_calls == 5

    second = GeminiJudge("g", api_key="k", cache=cache, transport=FakeTransport(reply))
    assert second.score(point_request(*clips)).score == 3.0
    assert second.http_calls == 0

    write_wav(clips[1], value=99)  # same path, new audio content
    third = GeminiJudge("g", api_key="k", cache=cache, transport=FakeTransport(reply))
    third.score(point_request(*clips))
    assert third.http_calls == 5


def test_pairwise_uses_temperature_zero(clips):
    context, output = clips
    transport = FakeTransport(lambda p: gemini_reply("Feedback: A is closer. [RESULT] A"))
    judge = GeminiJudge("g", api_key="k", transport=transport)
    prompt = RenderedPrompt(
        "Compare.",
        (AudioClip("input_audio", context), AudioClip("output_a", output), AudioClip("output_b", context)),
        "p",
    )
    result = judge.compare(PairwiseRequest("sys", "s1", "s2a", "c", prompt, system_first=True))
    assert result.status == SCORED and result.verdict is PairwiseVerdict.FIRST
    assert transport.calls[0][2]["generationConfig"]["temperature"] == 0.0


def test_gemini_skips_thought_parts_and_reports_blocked():
    judge = GeminiJudge("g", api_key="k", transport=FakeTransport(lambda p: {}))
    reply = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "thinking...", "thought": True}, {"text": "Feedback: x [RESULT] 2"}]
                }
            }
        ]
    }
    assert judge.extract_text(reply) == "Feedback: x [RESULT] 2"
    with pytest.raises(ValueError, match="SAFETY"):
        judge.extract_text({"promptFeedback": {"blockReason": "SAFETY"}})
