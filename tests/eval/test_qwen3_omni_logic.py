"""Token-level logic of the Qwen judge, with a toy character tokenizer.

The toy tokenizer has one token per character, so the position of every digit is known
and the expected grade can be computed by hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from cosynth.eval.judges.protocol import ABSTAINED, FAILED, SCORED
from cosynth.eval.judges.qwen3_omni import (
    find_grade_step,
    grade_distribution,
    grade_token_ids,
    pointwise_from_generation,
)

VOCAB = [chr(c) for c in range(32, 127)] + ["\n", "<multi>"]
INDEX = {tok: i for i, tok in enumerate(VOCAB)}


def encode(text: str) -> list[int]:
    return [INDEX[ch] for ch in text]


def decode(ids) -> str:
    return "".join(VOCAB[i] for i in ids)


GRADE_IDS = grade_token_ids(encode)


def logits_with(probs_by_grade: dict[int, float], *, other_mass: float = 0.0) -> np.ndarray:
    """Full-vocabulary logits whose softmax puts the given mass on grade tokens."""
    p = np.full(len(VOCAB), 1e-12)
    for grade, value in probs_by_grade.items():
        p[GRADE_IDS[grade - 1]] = value
    p[INDEX["N"]] = other_mass if other_mass else 1e-12
    p /= p.sum()
    return np.log(p)


def test_grade_ids_must_be_single_tokens():
    assert len(GRADE_IDS) == 5
    with pytest.raises(ValueError, match="single token"):
        grade_token_ids(lambda s: [1, 2])


def test_find_grade_step_picks_the_grade_after_the_last_marker():
    text = "Feedback: rated 3 at first [RESULT] 4"
    ids = encode(text)
    step = find_grade_step(ids, decode, GRADE_IDS)
    assert step == len(text) - 1
    # A digit inside the feedback is not the grade.
    assert decode([ids[step]]) == "4"


def test_find_grade_step_rejects_digit_not_directly_after_marker():
    assert find_grade_step(encode("Feedback: ok [RESULT] N/A, 3 maybe"), decode, GRADE_IDS) is None
    assert find_grade_step(encode("Feedback: ok [RESULT] 34"), decode, GRADE_IDS) is None


def test_grade_distribution_renormalizes_and_reports_mass():
    logits = logits_with({3: 0.2, 4: 0.5, 5: 0.1}, other_mass=0.2)
    probs, mass = grade_distribution(logits, GRADE_IDS)
    assert mass == pytest.approx(0.8, abs=1e-6)
    assert probs == pytest.approx([0, 0, 0.25, 0.625, 0.125], abs=1e-6)


def test_expected_grade_from_generation_matches_hand_computation():
    text = "Feedback: mostly fits the scene [RESULT] 4"
    ids = encode(text)
    logits = [np.zeros(len(VOCAB))] * len(ids)
    logits[-1] = logits_with({3: 0.3, 4: 0.6, 5: 0.1})
    result = pointwise_from_generation(text, ids, logits, decode=decode, grade_ids=GRADE_IDS)
    assert result.status == SCORED
    assert result.text_score == 4
    assert result.score == pytest.approx(3 * 0.3 + 4 * 0.6 + 5 * 0.1, abs=1e-6)
    assert result.prob_mass == pytest.approx(1.0, abs=1e-6)


def test_abstention_and_parse_failure_propagate():
    text = "Feedback: silent clip [RESULT] N/A"
    abst = pointwise_from_generation(text, encode(text), None, decode=decode, grade_ids=GRADE_IDS)
    assert abst.status == ABSTAINED and abst.score is None
    bad = "Feedback: x [RESULT] 7"
    fail = pointwise_from_generation(bad, encode(bad), None, decode=decode, grade_ids=GRADE_IDS)
    assert fail.status == FAILED


def test_text_and_token_disagreement_is_a_failure():
    """If decoding was post-processed (e.g. stripped), the step index could point elsewhere."""
    text = "Feedback: x [RESULT] 4"
    ids = encode("Feedback: x [RESULT] 2")
    logits = [np.zeros(len(VOCAB))] * len(ids)
    result = pointwise_from_generation(text, ids, logits, decode=decode, grade_ids=GRADE_IDS)
    assert result.status == FAILED and "disagrees" in result.error
