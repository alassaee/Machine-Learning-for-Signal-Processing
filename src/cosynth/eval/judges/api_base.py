"""Request and cache audio judgments from Gemini and OpenAI.

Individual scores average a fixed number of valid grades. Pairwise comparisons
use the first valid verdict. Each sample has its own cache entry.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from cosynth.eval.judges.parsing import ABSTAINED as PARSE_ABSTAINED
from cosynth.eval.judges.parsing import PARSED, parse_pairwise, parse_pointwise
from cosynth.eval.judges.protocol import (
    ABSTAINED,
    FAILED,
    SCORED,
    PairwiseRequest,
    PairwiseResult,
    PointwiseRequest,
    PointwiseResult,
    RenderedPrompt,
    ScoreMethod,
)
from cosynth.eval.scoring.expected_grade import mean_of_samples

RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class HttpError(RuntimeError):
    def __init__(self, status: int | None, message: str):
        super().__init__(f"HTTP {status}: {message}" if status is not None else message)
        self.status = status


class HttpTransport(Protocol):
    def post_json(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float
    ) -> dict: ...


class UrllibTransport:
    def post_json(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any], timeout: float
    ) -> dict:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, method="POST", headers={"Content-Type": "application/json", **headers}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise HttpError(exc.code, body) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise HttpError(None, f"network error: {exc}") from exc


def post_with_retries(
    transport: HttpTransport,
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    *,
    max_attempts: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    timeout: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Retry rate limits, server errors and network errors with exponential backoff."""
    for attempt in range(1, max_attempts + 1):
        try:
            return transport.post_json(url, headers, payload, timeout)
        except HttpError as exc:
            retryable = exc.status is None or exc.status in RETRYABLE_STATUS
            if not retryable or attempt == max_attempts:
                raise
            sleep(min(max_delay, base_delay * 2 ** (attempt - 1)))
    raise AssertionError("unreachable")


class ResponseCache:
    """One JSON file per completion under ``root/<k[:2]>/<k>.json``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    @staticmethod
    def key(fields: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> str | None:
        path = self._path(key)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["response"]

    def put(self, key: str, fields: Mapping[str, Any], response: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fields": fields, "response": response}, sort_keys=True), encoding="utf-8")
        tmp.replace(path)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wav_base64(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError(f"only WAV clips are supported, got {path}")
    return base64.b64encode(path.read_bytes()).decode("ascii")


@dataclass(frozen=True, slots=True)
class HttpCall:
    url: str
    headers: dict[str, str]
    payload: dict[str, Any]


class SampledApiJudge:
    """Base class: subclasses build the HTTP call and extract the response text."""

    family = "api"
    endpoint = "api"

    def __init__(
        self,
        judge_id: str,
        model: str,
        *,
        n_samples: int = 5,
        temperature: float = 1.0,
        pairwise_temperature: float = 0.0,
        max_extra_samples: int = 3,
        max_output_tokens: int = 2048,
        cache: ResponseCache | None = None,
        cache_namespace: str = "v1",
        transport: HttpTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 5,
        timeout: float = 120.0,
    ):
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        self.judge_id = judge_id
        self.model = model
        self.n_samples = n_samples
        self.temperature = temperature
        self.pairwise_temperature = pairwise_temperature
        self.max_extra_samples = max_extra_samples
        self.max_output_tokens = max_output_tokens
        self.cache = cache
        self.cache_namespace = cache_namespace
        self.transport = transport or UrllibTransport()
        self.sleep = sleep
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.http_calls = 0

    def build_call(self, prompt: RenderedPrompt, *, temperature: float) -> HttpCall:
        raise NotImplementedError

    def extract_text(self, response: Mapping[str, Any]) -> str:
        raise NotImplementedError

    def complete(
        self, prompt: RenderedPrompt, *, temperature: float, sample_index: int, pairwise: bool = False
    ) -> str:
        fields = {
            "endpoint": self.endpoint,
            "model": self.model,
            "prompt_sha256": prompt.sha256,
            "audio_sha256": [file_sha256(c.path) for c in prompt.clips],
            "temperature": temperature,
            "sample_index": sample_index,
            "max_output_tokens": self.max_output_tokens,
            "namespace": self.cache_namespace,
            "pairwise": pairwise,
        }
        key = ResponseCache.key(fields)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                return cached
        call = self.build_call(prompt, temperature=temperature)
        self.http_calls += 1
        response = post_with_retries(
            self.transport,
            call.url,
            call.headers,
            call.payload,
            max_attempts=self.max_attempts,
            timeout=self.timeout,
            sleep=self.sleep,
        )
        text = self.extract_text(response)
        parsed = parse_pairwise(text) if pairwise else parse_pointwise(text)
        if self.cache is not None and parsed.status in {PARSED, PARSE_ABSTAINED}:
            self.cache.put(key, fields, text)
        return text

    def score(self, request: PointwiseRequest) -> PointwiseResult:
        """Draw grades until ``n_samples`` are valid or the extra budget is spent.

        A majority of ``N/A`` answers makes the item abstained; otherwise too few valid
        grades make it failed. Exactly ``n_samples`` valid grades are averaged.
        """
        method = ScoreMethod.MEAN_OF_SAMPLES
        grades: list[int] = []
        raws: list[str] = []
        abstentions = 0
        errors: list[str] = []
        for index in range(self.n_samples + self.max_extra_samples):
            if len(grades) == self.n_samples:
                break
            try:
                raw = self.complete(request.prompt, temperature=self.temperature, sample_index=index)
            except (HttpError, ValueError, KeyError) as exc:
                errors.append(str(exc))
                if (
                    isinstance(exc, HttpError)
                    and exc.status is not None
                    and exc.status not in RETRYABLE_STATUS
                ):
                    break
                continue
            raws.append(raw)
            parsed = parse_pointwise(raw)
            if parsed.status == PARSED:
                grades.append(parsed.score)
            elif parsed.status == PARSE_ABSTAINED:
                abstentions += 1
                if abstentions > self.n_samples // 2:
                    return PointwiseResult(
                        None, method, ABSTAINED, samples=tuple(grades), raw_responses=tuple(raws)
                    )
            else:
                errors.append(parsed.error or "parse failed")
        if len(grades) < self.n_samples:
            return PointwiseResult(
                None,
                method,
                FAILED,
                samples=tuple(grades),
                raw_responses=tuple(raws),
                error=f"{len(grades)}/{self.n_samples} valid samples; " + "; ".join(errors[-3:]),
            )
        return PointwiseResult(
            mean_of_samples(grades, n_required=self.n_samples),
            method,
            SCORED,
            samples=tuple(grades),
            raw_responses=tuple(raws),
        )

    def compare(self, request: PairwiseRequest) -> PairwiseResult:
        last_raw, last_error = "", None
        for index in range(2):
            try:
                raw = self.complete(
                    request.prompt, temperature=self.pairwise_temperature, sample_index=index, pairwise=True
                )
            except (HttpError, ValueError, KeyError) as exc:
                last_error = str(exc)
                if (
                    isinstance(exc, HttpError)
                    and exc.status is not None
                    and exc.status not in RETRYABLE_STATUS
                ):
                    break
                continue
            parsed = parse_pairwise(raw)
            if parsed.status == PARSED:
                return PairwiseResult(parsed.verdict, SCORED, raw_response=raw)
            last_raw, last_error = raw, parsed.error
        return PairwiseResult(None, FAILED, raw_response=last_raw, error=last_error)
