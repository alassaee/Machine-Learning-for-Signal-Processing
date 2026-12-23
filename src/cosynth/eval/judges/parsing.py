"""Parse judge responses of the form ``Feedback: ... [RESULT] <verdict>``.

The pointwise rules are identical to SpeechAudioLM's ``parse_prometheus_result`` so a
response is accepted or rejected the same way by both evaluators: the last ``[RESULT]``
marker wins, the feedback before it must be non-empty, and the verdict must be exactly
one integer 1–5 or ``N/A``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from cosynth.eval.scoring.win_rate import PairwiseVerdict

PARSED = "parsed"
ABSTAINED = "abstained"
PARSE_FAILED = "parse_failed"

_RESULT_MARKER = re.compile(r"\[RESULT\]\s*([^\r\n]*)", flags=re.IGNORECASE)
_FEEDBACK_PREFIX = re.compile(r"^\s*Feedback:\s*", flags=re.IGNORECASE)
_NOT_APPLICABLE = re.compile(r"N/?A|null", flags=re.IGNORECASE)
_GRADE = re.compile(r"[1-5]")
_VERDICTS = {"a": PairwiseVerdict.FIRST, "b": PairwiseVerdict.SECOND, "tie": PairwiseVerdict.TIE}


@dataclass(frozen=True, slots=True)
class ParsedGrade:
    score: int | None
    status: str
    feedback: str = ""
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ParsedVerdict:
    verdict: PairwiseVerdict | None
    status: str
    feedback: str = ""
    error: str | None = None


def parse_pointwise(raw: str) -> ParsedGrade:
    split = _split_result(raw)
    if isinstance(split, str):
        return ParsedGrade(None, PARSE_FAILED, error=split)
    feedback, result = split
    if _NOT_APPLICABLE.fullmatch(result):
        return ParsedGrade(None, ABSTAINED, feedback=feedback)
    if not _GRADE.fullmatch(result):
        return ParsedGrade(None, PARSE_FAILED, feedback=feedback, error=f"invalid grade {result!r}")
    return ParsedGrade(int(result), PARSED, feedback=feedback)


def parse_pairwise(raw: str) -> ParsedVerdict:
    """``A`` → first-presented output preferred, ``B`` → second, ``TIE`` → neither."""
    split = _split_result(raw)
    if isinstance(split, str):
        return ParsedVerdict(None, PARSE_FAILED, error=split)
    feedback, result = split
    verdict = _VERDICTS.get(result.lower())
    if verdict is None:
        return ParsedVerdict(None, PARSE_FAILED, feedback=feedback, error=f"invalid verdict {result!r}")
    return ParsedVerdict(verdict, PARSED, feedback=feedback)


def _split_result(raw: str) -> tuple[str, str] | str:
    """Return ``(feedback, result_text)`` or an error message."""
    matches = list(_RESULT_MARKER.finditer(raw or ""))
    if not matches:
        return "missing [RESULT] marker"
    last = matches[-1]
    feedback = _FEEDBACK_PREFIX.sub("", raw[: last.start()].strip()).strip()
    if not feedback:
        return "feedback must be non-empty"
    return feedback, last.group(1).strip()
