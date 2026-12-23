"""Qwen3-Omni judge returning both the paper's text grade and the expected grade.

Decoding is greedy, exactly like SpeechAudioLM's judge, so the generated text (and its
``[RESULT] k``) is the paper's score. In the same call the per-step logits are kept; at the
step where the grade digit after ``[RESULT]`` is emitted, the softmax restricted to the
tokens ``1``…``5`` gives p(k) and the expected grade Σ k p(k).

The model-dependent part (:class:`Qwen3OmniJudge`) needs a GPU and has not been run in
this repository; the token logic below is pure and unit-tested.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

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
from cosynth.eval.scoring.expected_grade import DEFAULT_GRADES, expected_grade

_RESULT_BEFORE = re.compile(r"\[RESULT\][ \t]*$", flags=re.IGNORECASE)


def grade_token_ids(encode: Callable[[str], Sequence[int]], grades: Sequence[int] = DEFAULT_GRADES) -> tuple[int, ...]:
    """Token id of each grade digit; each grade must be a single token."""
    ids = []
    for grade in grades:
        encoded = list(encode(str(grade)))
        if len(encoded) != 1:
            raise ValueError(f"grade {grade} is not a single token: {encoded}")
        ids.append(int(encoded[0]))
    if len(set(ids)) != len(ids):
        raise ValueError(f"grade tokens are not distinct: {ids}")
    return tuple(ids)


def find_grade_step(
    token_ids: Sequence[int],
    decode: Callable[[Sequence[int]], str],
    grade_ids: Sequence[int],
) -> int | None:
    """Index of the generated grade token that follows the last ``[RESULT]`` marker."""
    allowed = set(int(i) for i in grade_ids)
    ids = [int(t) for t in token_ids]
    for step in range(len(ids) - 1, -1, -1):
        if ids[step] not in allowed:
            continue
        if _RESULT_BEFORE.search(decode(ids[:step])) and not decode(ids[step + 1 :]).split("\n", 1)[0].strip():
            return step
    return None


def grade_distribution(step_logits: Sequence[float] | np.ndarray, grade_ids: Sequence[int]) -> tuple[np.ndarray, float]:
    """Renormalized p(grade) at one decoding step, and the probability mass on grades.

    ``step_logits`` covers the full vocabulary. A low mass means the model put most of
    its probability on non-grade tokens (e.g. ``N``) and the expected grade is fragile.
    """
    z = np.asarray(step_logits, dtype=np.float64).reshape(-1)
    z = z - z.max()
    log_norm = np.log(np.exp(z).sum())
    grade_logp = z[list(grade_ids)] - log_norm
    probs_full = np.exp(grade_logp)
    mass = float(probs_full.sum())
    if mass <= 0.0:
        raise ValueError("no probability mass on grade tokens")
    return probs_full / mass, mass


class Qwen3OmniJudge:
    family = "qwen"

    def __init__(
        self,
        model_path: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        *,
        judge_id: str = "qwen3_omni",
        max_tokens: int = 512,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
        grades: Sequence[int] = DEFAULT_GRADES,
    ):
        self.judge_id = judge_id
        self.model = model_path
        self.max_tokens = max_tokens
        self.local_files_only = local_files_only
        self.trust_remote_code = trust_remote_code
        self.grades = tuple(grades)
        self._model: Any = None
        self._processor: Any = None
        self._grade_ids: tuple[int, ...] | None = None

    def score(self, request: PointwiseRequest) -> PointwiseResult:
        text, generated, logits = self._generate(request.prompt, keep_logits=True)
        return pointwise_from_generation(
            text,
            generated,
            logits,
            decode=self._decode,
            grade_ids=self._grade_ids,
            grades=self.grades,
        )

    def compare(self, request: PairwiseRequest) -> PairwiseResult:
        text, _, _ = self._generate(request.prompt, keep_logits=False)
        parsed = parse_pairwise(text)
        if parsed.status != PARSED:
            return PairwiseResult(None, FAILED, raw_response=text, error=parsed.error)
        return PairwiseResult(parsed.verdict, SCORED, raw_response=text)

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        self._processor = Qwen3OmniMoeProcessor.from_pretrained(
            self.model,
            local_files_only=self.local_files_only,
            trust_remote_code=self.trust_remote_code,
            use_fast=False,
        )
        self._model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            self.model,
            local_files_only=self.local_files_only,
            trust_remote_code=self.trust_remote_code,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        tokenizer = self._processor.tokenizer
        self._grade_ids = grade_token_ids(lambda s: tokenizer.encode(s, add_special_tokens=False), self.grades)

    def _decode(self, ids: Sequence[int]) -> str:
        return self._processor.tokenizer.decode(list(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def _generate(self, prompt: RenderedPrompt, *, keep_logits: bool) -> tuple[str, list[int], list[np.ndarray] | None]:
        self._load()
        import torch
        from qwen_omni_utils import process_mm_info

        content: list[dict[str, str]] = [{"type": "text", "text": prompt.text}]
        content.extend({"type": "audio", "audio": str(clip.path)} for clip in prompt.clips)
        conversation = [{"role": "user", "content": content}]
        chat = self._processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
        inputs = self._processor(
            text=chat, audio=audios, images=images, videos=videos,
            return_tensors="pt", padding=True, use_audio_in_video=False,
        ).to(self._model.device)
        for key, value in list(inputs.items()):
            if getattr(value, "is_floating_point", lambda: False)():
                inputs[key] = value.to(self._model.dtype)
        kwargs = {
            "max_new_tokens": self.max_tokens,
            "return_audio": False,
            "thinker_return_dict_in_generate": True,
            "do_sample": False,
        }
        if keep_logits:
            kwargs["thinker_output_logits"] = True
        with torch.inference_mode():
            output = self._model.generate(**inputs, **kwargs)
        output = output[0] if isinstance(output, tuple) else output
        prompt_len = inputs["input_ids"].shape[1]
        generated = output.sequences[0, prompt_len:].tolist()
        text = self._decode(generated).strip()
        logits = None
        if keep_logits:
            step_logits = getattr(output, "logits", None)
            if step_logits is None:
                raise RuntimeError("generate() returned no logits; thinker_output_logits was not honoured")
            logits = [step[0].float().cpu().numpy() for step in step_logits]
        return text, generated, logits


def pointwise_from_generation(
    text: str,
    generated: Sequence[int],
    logits: Sequence[np.ndarray] | None,
    *,
    decode: Callable[[Sequence[int]], str],
    grade_ids: Sequence[int],
    grades: Sequence[int] = DEFAULT_GRADES,
) -> PointwiseResult:
    """Combine the paper-style text grade and the logit-based expected grade."""
    parsed = parse_pointwise(text)
    method = ScoreMethod.EXPECTED_GRADE
    if parsed.status == PARSE_ABSTAINED:
        return PointwiseResult(None, method, ABSTAINED, raw_responses=(text,))
    if parsed.status != PARSED:
        return PointwiseResult(None, method, FAILED, raw_responses=(text,), error=parsed.error)
    step = find_grade_step(generated, decode, grade_ids)
    if step is None or logits is None or step >= len(logits):
        return PointwiseResult(
            None, method, FAILED, text_score=parsed.score, raw_responses=(text,),
            error="grade token after [RESULT] not found in generated ids",
        )
    emitted = grades[list(grade_ids).index(int(generated[step]))]
    if emitted != parsed.score:
        return PointwiseResult(
            None, method, FAILED, text_score=parsed.score, raw_responses=(text,),
            error=f"grade token {emitted} disagrees with parsed grade {parsed.score}",
        )
    probs, mass = grade_distribution(logits[step], grade_ids)
    return PointwiseResult(
        expected_grade(probs, grades),
        method,
        SCORED,
        probs=tuple(float(p) for p in probs),
        prob_mass=mass,
        text_score=parsed.score,
        raw_responses=(text,),
    )
