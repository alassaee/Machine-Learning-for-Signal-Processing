"""Judge prompts.

Pointwise prompts are produced by SpeechAudioLM's own ``build_prompt_record`` so the
text, rubric, and audio attachment order are byte-identical to the paper's evaluator;
only the scoring protocol around them changes.

Pairwise prompts are new (``cosynth_pairwise_v1``). They reuse the paper's criterion
name, criterion boundary, and rubric, but present two outputs (A and B) and ask for
``[RESULT] A``, ``B`` or ``TIE``.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from cosynth.eval.io.manifest import EvalItem
from cosynth.eval.judges.protocol import AudioClip, RenderedPrompt

PAPER_VARIANT = "plausibility"
PAIRWISE_PROMPT_VERSION = "cosynth_pairwise_v1"

SPEECHAUDIOLM_DIRECTIONS = {"a2s": "audio_to_speech", "s2a": "speech_to_audio"}

PAPER_CRITERIA = {
    "a2s": (
        "target_modality_success",
        "perceptual_audio_quality",
        "scenario_plausibility",
        "controlled_detail",
        "expressive_delivery_fit",
    ),
    "s2a": (
        "target_modality_success",
        "perceptual_audio_quality",
        "scenario_plausibility",
        "controlled_detail",
        "contextual_acoustic_fit",
    ),
}

CRITERION_ABBREVIATIONS = {
    "target_modality_success": "MS",
    "perceptual_audio_quality": "PQ",
    "scenario_plausibility": "SP",
    "controlled_detail": "CD",
    "expressive_delivery_fit": "EF",
    "contextual_acoustic_fit": "AF",
}

_OUTPUT_LABELS = {"a2s": "GENERATED SPEECH AUDIO", "s2a": "GENERATED ENVIRONMENTAL AUDIO"}
_INPUT_LABELS = {"a2s": "INPUT ENVIRONMENTAL AUDIO (context)", "s2a": "INPUT SPEECH AUDIO (context)"}

_PAIRWISE_INSTRUCTIONS = {
    ("a2s", False): (
        "You are comparing two end-to-end SpeechAudio LM generations for the same input. "
        "Clip 1 is the input environmental audio scene. Output A and Output B are two candidate "
        "speech responses to that scene.\n\n"
        "A good output is human speech that could plausibly be spoken in, after, or because of "
        "the input environmental audio scene. Use Clip 1 as context only; judge Output A and "
        "Output B.\n\n"
        "Evaluate only the specified criterion. Do not evaluate overall quality. Do not assume "
        "access to captions, transcripts, or reference text. Base your judgment only on what you hear."
    ),
    ("s2a", False): (
        "You are comparing two end-to-end SpeechAudio LM generations for the same input. "
        "Clip 1 is the input speech. Output A and Output B are two candidate environmental audio "
        "scenes generated for that speech.\n\n"
        "A good output is a non-speech environmental audio scene in which, after which, or because "
        "of which the input speech could plausibly have been spoken. Use Clip 1 as context only; "
        "judge Output A and Output B.\n\n"
        "Evaluate only the specified criterion. Do not evaluate overall quality. Do not assume "
        "access to captions, transcripts, or reference text. Base your judgment only on what you hear."
    ),
    ("a2s", True): (
        "You are comparing two generated speech clips, Output A and Output B. Judge them on the "
        "specified criterion only, from what you can hear in each clip on its own. Do not evaluate "
        "overall quality and do not assume access to captions, transcripts, or reference text."
    ),
    ("s2a", True): (
        "You are comparing two generated environmental audio clips, Output A and Output B. Judge "
        "them on the specified criterion only, from what you can hear in each clip on its own. Do "
        "not evaluate overall quality and do not assume access to captions, transcripts, or "
        "reference text."
    ),
}

PAIRWISE_TEMPLATE = """###Task Description:
An instruction, ordered audio clips, and a score rubric representing one evaluation criterion are given. Output A and Output B are two generated outputs for the same input.
1. Listen carefully to all attached audio clips in the listed order.
2. Compare Output A and Output B strictly according to the given criterion and rubric, not in general.
3. Write concise, objective feedback comparing the two outputs on this criterion.
4. Then decide which output better satisfies the criterion: A, B, or TIE when they satisfy it equally well or equally poorly.
5. The output format should be exactly:
Feedback: (write concise comparative feedback for this criterion) [RESULT] (A, B, or TIE)
6. Do not generate any other opening, closing, or explanation.
7. The order in which the two outputs are presented is random and carries no information.

###The instruction to evaluate:
{instruction}

###Audio clips:
{audio_clip_description}

###Score Rubric:
The rubric below describes levels 1 to 5 for a single output. Use it as the standard for deciding which output is better on this criterion.{clip_note}
{rubric}

###Feedback:
"""

_CLIP_NOTE = (
    " The rubric was written for one output at a time: where it says Clip 1 it means the input "
    "clip, and where it says Clip 2 it means the output being assessed. Apply it to Output A and "
    "to Output B in turn."
)


class PromptSourceError(RuntimeError):
    """SpeechAudioLM is missing or does not expose the expected prompt builder."""


@dataclass(frozen=True, slots=True)
class PromptSource:
    root: Path
    commit: str | None
    pointwise_version: str


class SpeechAudioLMPrompts:
    """Pointwise prompts from SpeechAudioLM plus the cosynth pairwise prompt."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self._module = _load_prompt_module(self.root)
        self.pointwise_version = str(self._module.PROMPT_VERSIONS[PAPER_VARIANT])
        self.source = PromptSource(self.root, _git_commit(self.root), self.pointwise_version)
        for direction, criteria in PAPER_CRITERIA.items():
            available = tuple(self.criteria(direction))
            if set(available) != set(criteria):
                raise PromptSourceError(
                    f"SpeechAudioLM {direction} criteria {available} differ from {criteria}"
                )

    def criteria(self, direction: str) -> tuple[str, ...]:
        weights = self._module.CRITERION_WEIGHTS[(PAPER_VARIANT, SPEECHAUDIOLM_DIRECTIONS[direction])]
        return tuple(weights)

    def criterion_weights(self, direction: str) -> dict[str, float]:
        weights = self._module.CRITERION_WEIGHTS[(PAPER_VARIANT, SPEECHAUDIOLM_DIRECTIONS[direction])]
        return {name: float(value) for name, value in weights.items()}

    def _record(self, *, direction: str, criterion: str, generated: Path, context: Path) -> dict:
        return self._module.build_prompt_record(
            variant=PAPER_VARIANT,
            direction=SPEECHAUDIOLM_DIRECTIONS[direction],
            criterion=criterion,
            generated_audio_file=str(generated),
            source_audio_file=str(context),
        )

    def pointwise(self, item: EvalItem, criterion: str) -> RenderedPrompt:
        record = self._record(
            direction=item.direction,
            criterion=criterion,
            generated=item.generated_audio,
            context=item.input_audio,
        )
        clips = tuple(AudioClip(a["role"], Path(a["path"])) for a in record["audio_attachments"])
        return RenderedPrompt(record["rendered_user_message"], clips, self.pointwise_version)

    def is_output_only(self, direction: str, criterion: str) -> bool:
        record = self._record(
            direction=direction, criterion=criterion, generated=Path("g.wav"), context=Path("c.wav")
        )
        return len(record["audio_attachments"]) == 1

    def pairwise(
        self,
        *,
        direction: str,
        criterion: str,
        context: Path,
        output_a: Path,
        output_b: Path,
    ) -> RenderedPrompt:
        record = self._record(direction=direction, criterion=criterion, generated=output_a, context=context)
        output_only = len(record["audio_attachments"]) == 1
        return render_pairwise(
            direction=direction,
            rendered_rubric=record["rendered_rubric"],
            output_only=output_only,
            context=context,
            output_a=output_a,
            output_b=output_b,
        )


def render_pairwise(
    *,
    direction: str,
    rendered_rubric: str,
    output_only: bool,
    context: Path,
    output_a: Path,
    output_b: Path,
) -> RenderedPrompt:
    label = _OUTPUT_LABELS[direction]
    clips: list[AudioClip] = []
    lines = ["The attached clips are provided in this exact order:"]
    if not output_only:
        clips.append(AudioClip("input_audio", context))
        lines.append(f"Clip 1 - {_INPUT_LABELS[direction]}")
    for name, path in (("A", output_a), ("B", output_b)):
        clips.append(AudioClip(f"output_{name.lower()}", path))
        lines.append(f"Clip {len(clips)} - Output {name}: {label}")
    text = PAIRWISE_TEMPLATE.format(
        instruction=_PAIRWISE_INSTRUCTIONS[(direction, output_only)],
        audio_clip_description="\n".join(lines),
        rubric=rendered_rubric,
        clip_note="" if output_only else _CLIP_NOTE,
    )
    return RenderedPrompt(text, tuple(clips), PAIRWISE_PROMPT_VERSION)


def _load_prompt_module(root: Path) -> ModuleType:
    """Import SpeechAudioLM's judge script by file path.

    SpeechAudioLM's ``scripts`` has no ``__init__.py`` and so does ours; loading by
    path avoids resolving the wrong ``scripts`` package. The root must be importable
    because the script imports ``scripts.run_geval_prometheus_criterion_v2``.
    """
    script = root / "scripts" / "run_geval_audio_qwen3_criterion.py"
    if not script.is_file():
        raise PromptSourceError(f"SpeechAudioLM judge script not found: {script}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    name = "_speechaudiolm_geval_audio"
    if name in sys.modules and Path(sys.modules[name].__file__).resolve() == script.resolve():
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, script)
    if spec is None or spec.loader is None:
        raise PromptSourceError(f"cannot import {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve their module through sys.modules
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    for name in ("build_prompt_record", "PROMPT_VERSIONS", "CRITERION_WEIGHTS"):
        if not hasattr(module, name):
            raise PromptSourceError(f"{script} does not define {name}")
    return module


def _git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None
