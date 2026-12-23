"""Response parsing: unit rules + equivalence with SpeechAudioLM's parser."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from cosynth.eval.judges.parsing import (
    ABSTAINED,
    PARSE_FAILED,
    PARSED,
    parse_pairwise,
    parse_pointwise,
)
from cosynth.eval.scoring.win_rate import PairwiseVerdict
from tests.eval.conftest import speechaudiolm_root

POINTWISE_CORPUS = [
    "Feedback: clear speech. [RESULT] 4",
    "Feedback: fine [RESULT]5",
    "feedback: lower-case marker [result] 2",
    "Feedback: first [RESULT] 2 then revised [RESULT] 3",
    "Feedback: first [RESULT] 2\nthen revised [RESULT] 3",
    "Feedback: cannot hear anything [RESULT] N/A",
    "Feedback: x [RESULT] NA",
    "Feedback: x [RESULT] null",
    "Feedback: out of range [RESULT] 6",
    "Feedback: zero [RESULT] 0",
    "Feedback: decimal [RESULT] 3.5",
    "Feedback: trailing period [RESULT] 4.",
    "Feedback: two numbers [RESULT] 4 5",
    "Feedback: words [RESULT] four",
    "Feedback: [RESULT] 3",
    "[RESULT] 3",
    "No marker at all, score 4",
    "",
    "Feedback: multi\nline feedback\n[RESULT] 1\n",
    "Feedback: result on next line [RESULT]\n3",
    "Some preamble without the prefix [RESULT] 5",
]


@pytest.mark.parametrize(
    ("raw", "score", "status"),
    [
        ("Feedback: good [RESULT] 4", 4, PARSED),
        ("Feedback: a [RESULT] 2\nrevised [RESULT] 5", 5, PARSED),
        # The marker captures to end of line, so a second marker on the same line
        # is part of one invalid result (SpeechAudioLM behaves the same).
        ("Feedback: a [RESULT] 2 ... [RESULT] 5", None, PARSE_FAILED),
        ("Feedback: silent [RESULT] N/A", None, ABSTAINED),
        ("Feedback: x [RESULT] 6", None, PARSE_FAILED),
        ("Feedback: x [RESULT] 4.", None, PARSE_FAILED),
        ("Feedback: [RESULT] 4", None, PARSE_FAILED),
        ("score 4", None, PARSE_FAILED),
    ],
)
def test_pointwise_rules(raw, score, status):
    parsed = parse_pointwise(raw)
    assert (parsed.score, parsed.status) == (score, status)


@pytest.mark.parametrize(
    ("raw", "verdict"),
    [
        ("Feedback: A is clearer. [RESULT] A", PairwiseVerdict.FIRST),
        ("Feedback: B fits. [RESULT] b", PairwiseVerdict.SECOND),
        ("Feedback: same. [RESULT] TIE", PairwiseVerdict.TIE),
        ("Feedback: same. [RESULT] tie", PairwiseVerdict.TIE),
        ("Feedback: hmm [RESULT] A\non reflection [RESULT] B", PairwiseVerdict.SECOND),
    ],
)
def test_pairwise_valid(raw, verdict):
    parsed = parse_pairwise(raw)
    assert parsed.status == PARSED and parsed.verdict is verdict


@pytest.mark.parametrize(
    "raw",
    [
        "Feedback: x [RESULT] A or B",
        "Feedback: x [RESULT] Output A",
        "[RESULT] A",
        "Feedback: x [RESULT] 4",
        "A",
    ],
)
def test_pairwise_invalid(raw):
    parsed = parse_pairwise(raw)
    assert parsed.status == PARSE_FAILED and parsed.verdict is None


def _load_reference_parser():
    root = speechaudiolm_root()
    if root is None:
        pytest.skip("SpeechAudioLM checkout not found (set SPEECHAUDIOLM_ROOT)")
    path = root / "scripts" / "run_geval_prometheus_criterion_v2.py"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    name = "_sal_prometheus_v2"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except ImportError as exc:  # optional heavy deps of the reference script
            del sys.modules[name]
            pytest.skip(f"cannot import reference parser: {exc}")
    return sys.modules[name].parse_prometheus_result


@pytest.mark.parametrize("raw", POINTWISE_CORPUS)
def test_pointwise_parser_agrees_with_speechaudiolm(raw):
    """Eval-paper and Eval-new must accept, abstain, and reject the same responses."""
    reference = _load_reference_parser()
    ours = parse_pointwise(raw)
    try:
        theirs = reference(raw)
    except ValueError:
        assert ours.status == PARSE_FAILED
        return
    assert ours.status == theirs["parse_status"]
    assert ours.score == theirs["score"]
    assert ours.feedback == theirs["feedback"]
