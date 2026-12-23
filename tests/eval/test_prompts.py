"""Prompt reuse against the real SpeechAudioLM checkout (skipped if absent)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cosynth.eval.io.manifest import EvalItem
from cosynth.eval.judges.parsing import PARSED, parse_pairwise
from cosynth.eval.judges.prompts import (
    PAIRWISE_PROMPT_VERSION,
    PAPER_CRITERIA,
    SpeechAudioLMPrompts,
)
from tests.eval.conftest import speechaudiolm_root


@pytest.fixture(scope="module")
def prompts():
    root = speechaudiolm_root()
    if root is None:
        pytest.skip("SpeechAudioLM checkout not found (set SPEECHAUDIOLM_ROOT)")
    return SpeechAudioLMPrompts(root)


def _item(direction: str) -> EvalItem:
    return EvalItem(
        sample_id="s1",
        system_id="sys",
        direction=direction,
        input_audio=Path("/data/context_clip.wav"),
        generated_audio=Path("/runs/generated_clip.wav"),
        reference_audio=Path("/data/reference_clip.wav"),
    )


def test_paper_criteria_and_equal_weights(prompts):
    for direction, criteria in PAPER_CRITERIA.items():
        assert set(prompts.criteria(direction)) == set(criteria)
        assert set(prompts.criterion_weights(direction).values()) == {1.0}
    assert prompts.pointwise_version == "geval_audio_plausibility_v9_criterion_evidence_boundaries"


def test_pointwise_is_the_paper_prompt(prompts):
    module = prompts._module
    for direction, sal_direction in (("a2s", "audio_to_speech"), ("s2a", "speech_to_audio")):
        item = _item(direction)
        for criterion in PAPER_CRITERIA[direction]:
            prompt = prompts.pointwise(item, criterion)
            reference = module.build_prompt_record(
                variant="plausibility",
                direction=sal_direction,
                criterion=criterion,
                generated_audio_file=str(item.generated_audio),
                source_audio_file=str(item.input_audio),
            )
            assert prompt.text == reference["rendered_user_message"]
            assert [c.path for c in prompt.clips] == [Path(a["path"]) for a in reference["audio_attachments"]]


def test_pointwise_clip_order_and_output_only(prompts):
    item = _item("s2a")
    sp = prompts.pointwise(item, "scenario_plausibility")
    assert [c.path for c in sp.clips] == [item.input_audio, item.generated_audio]
    assert "INPUT SPEECH AUDIO" in sp.text
    for output_only in ("perceptual_audio_quality", "target_modality_success"):
        prompt = prompts.pointwise(item, output_only)
        assert [c.path for c in prompt.clips] == [item.generated_audio]
    a2s_ms = prompts.pointwise(_item("a2s"), "target_modality_success")
    assert len(a2s_ms.clips) == 2  # A2S modality success uses the context clip


def test_pairwise_text_does_not_reveal_which_output_is_which(prompts):
    item = _item("a2s")
    for criterion in PAPER_CRITERIA["a2s"]:
        sys_first = prompts.pairwise(
            direction="a2s",
            criterion=criterion,
            context=item.input_audio,
            output_a=item.generated_audio,
            output_b=item.reference_audio,
        )
        ref_first = prompts.pairwise(
            direction="a2s",
            criterion=criterion,
            context=item.input_audio,
            output_a=item.reference_audio,
            output_b=item.generated_audio,
        )
        assert sys_first.text == ref_first.text
        assert sys_first.version == PAIRWISE_PROMPT_VERSION
        assert "generated_clip" not in sys_first.text and "reference_clip" not in sys_first.text
        assert [c.path for c in sys_first.clips][-2:] == [item.generated_audio, item.reference_audio]
        assert [c.path for c in ref_first.clips][-2:] == [item.reference_audio, item.generated_audio]


def test_pairwise_clip_layout_matches_description(prompts):
    item = _item("s2a")
    context = prompts.pairwise(
        direction="s2a",
        criterion="scenario_plausibility",
        context=item.input_audio,
        output_a=item.generated_audio,
        output_b=item.reference_audio,
    )
    assert [c.role for c in context.clips] == ["input_audio", "output_a", "output_b"]
    described = re.findall(r"^Clip (\d) - (.+)$", context.text, flags=re.MULTILINE)
    assert [n for n, _ in described] == ["1", "2", "3"]
    assert "Output A" in described[1][1] and "Output B" in described[2][1]
    assert "where it says Clip 2 it means the output being assessed" in context.text

    quality = prompts.pairwise(
        direction="s2a",
        criterion="perceptual_audio_quality",
        context=item.input_audio,
        output_a=item.generated_audio,
        output_b=item.reference_audio,
    )
    assert [c.role for c in quality.clips] == ["output_a", "output_b"]
    assert "Clip 1 - Output A" in quality.text


def test_pairwise_prompt_embeds_paper_rubric_and_answer_format(prompts):
    record = prompts._module.build_prompt_record(
        variant="plausibility",
        direction="speech_to_audio",
        criterion="controlled_detail",
        generated_audio_file="g.wav",
        source_audio_file="c.wav",
    )
    prompt = prompts.pairwise(
        direction="s2a",
        criterion="controlled_detail",
        context=Path("c.wav"),
        output_a=Path("a.wav"),
        output_b=Path("b.wav"),
    )
    assert record["rendered_rubric"] in prompt.text
    assert "[RESULT] (A, B, or TIE)" in prompt.text
    assert parse_pairwise("Feedback: A has a clearer scene. [RESULT] A").status == PARSED
