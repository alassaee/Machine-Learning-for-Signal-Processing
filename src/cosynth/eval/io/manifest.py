"""Read generation manifests into evaluation items.

Accepts SALM schema-v1, exported SpeechAudioLM records and native cosynth
generation manifests. Only the fields the evaluators need are read.

Field roles follow SpeechAudioLM's ``evaluation/runner.py``:

* A→S: ``input.audio_file`` is the context scene, ``input.speech_file`` the ground truth.
* S→A: ``input.speech_file`` is the context utterance, ``input.audio_file`` the ground truth.

Dataset paths in ``input`` are relative to the dataset root; the generated file in
``output`` is relative to the manifest directory.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

DIRECTIONS = ("a2s", "s2a")
GROUND_TRUTH_SYSTEM = "ground_truth"

_STAGE_TO_DIRECTION = {"a2s": "a2s", "t2s": "a2s", "s2a": "s2a", "t2a": "s2a"}
# (context field, ground-truth field) inside the row's ``input`` object.
_ROLE_FIELDS = {"a2s": ("audio_file", "speech_file"), "s2a": ("speech_file", "audio_file")}
_OUTPUT_FILE_KEYS = ("audio_file", "speech_file", "file")
_OUTPUT_TEXT_KEYS = ("generated_speech_text", "speech_transcription", "text")


class ManifestError(ValueError):
    """Raised when a manifest cannot be turned into evaluation items."""


@dataclass(frozen=True, slots=True)
class EvalItem:
    """One generated output to evaluate, with its context clip and ground truth."""

    sample_id: str
    system_id: str
    direction: str
    input_audio: Path
    generated_audio: Path
    reference_audio: Path | None
    speech_text: str | None = None
    audio_caption: str | None = None
    generated_text: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.system_id, self.sample_id)

    @property
    def is_reference(self) -> bool:
        """True when the "generated" clip is the ground truth itself."""
        return self.reference_audio is not None and self.generated_audio == self.reference_audio


@dataclass(frozen=True, slots=True)
class RowProblem:
    line: int
    sample_id: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class ManifestLoad:
    path: Path
    system_id: str
    items: tuple[EvalItem, ...]
    skipped: tuple[RowProblem, ...]
    errors: tuple[RowProblem, ...]


def load_eval_manifest(
    path: str | Path,
    *,
    system_id: str,
    direction: str | None = None,
    dataset_root: str | Path | None = None,
    require_files: bool = True,
    strict: bool = True,
) -> ManifestLoad:
    """Parse a manifest into :class:`EvalItem` rows.

    Rows whose ``status`` is not ``success`` are skipped (generation failures are not
    evaluation errors). Any other problem is an error; with ``strict=True`` the first
    errors are raised together, otherwise the faulty rows are dropped and reported.
    """
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise ManifestError(f"manifest not found: {manifest_path}")
    if direction is not None and direction not in DIRECTIONS:
        raise ManifestError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    root = Path(dataset_root) if dataset_root is not None else None

    items: list[EvalItem] = []
    skipped: list[RowProblem] = []
    errors: list[RowProblem] = []
    seen: set[str] = set()

    for line_no, row in _iter_rows(manifest_path, errors):
        sample_id = row.get("sample_id") if isinstance(row.get("sample_id"), str) else None
        if row.get("status", "success") != "success":
            skipped.append(RowProblem(line_no, sample_id, f"status={row.get('status')!r}"))
            continue
        try:
            item = _row_to_item(
                row,
                manifest_dir=manifest_path.parent,
                system_id=system_id,
                direction=direction,
                dataset_root=root,
                require_files=require_files,
            )
        except ManifestError as exc:
            errors.append(RowProblem(line_no, sample_id, str(exc)))
            continue
        if item.sample_id in seen:
            errors.append(RowProblem(line_no, item.sample_id, "duplicate sample_id"))
            continue
        seen.add(item.sample_id)
        items.append(item)

    directions = {item.direction for item in items}
    if len(directions) > 1:
        errors.append(RowProblem(0, None, f"manifest mixes directions {sorted(directions)}"))

    if strict and errors:
        shown = "; ".join(f"line {p.line} ({p.sample_id}): {p.reason}" for p in errors[:5])
        more = f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""
        raise ManifestError(f"{manifest_path}: {len(errors)} invalid rows: {shown}{more}")

    return ManifestLoad(
        path=manifest_path,
        system_id=system_id,
        items=tuple(items),
        skipped=tuple(skipped),
        errors=tuple(errors),
    )


def ground_truth_items(items: Iterable[EvalItem]) -> tuple[EvalItem, ...]:
    """Re-label each item's ground truth as the output of a ``ground_truth`` system."""
    return tuple(
        replace(
            item,
            system_id=GROUND_TRUTH_SYSTEM,
            generated_audio=item.reference_audio,
            generated_text=item.speech_text if item.direction == "a2s" else None,
        )
        for item in items
        if item.reference_audio is not None
    )


def _iter_rows(path: Path, errors: list[RowProblem]) -> Iterable[tuple[int, dict]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(RowProblem(line_no, None, f"invalid JSON: {exc.msg}"))
                continue
            if not isinstance(row, dict):
                errors.append(RowProblem(line_no, None, "row is not a JSON object"))
                continue
            yield line_no, row


def _row_to_item(
    row: dict,
    *,
    manifest_dir: Path,
    system_id: str,
    direction: str | None,
    dataset_root: Path | None,
    require_files: bool,
) -> EvalItem:
    sample_id = row.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ManifestError("missing sample_id")

    row_direction = _row_direction(row)
    if direction is not None and row_direction is not None and row_direction != direction:
        raise ManifestError(f"row direction {row_direction!r} != requested {direction!r}")
    resolved_direction = row_direction or direction
    if resolved_direction is None:
        raise ManifestError("direction is neither in the row (direction/stage) nor given")

    source = row.get("input", row.get("source"))
    output = row.get("output")
    if source == "cosynth":
        # GenerationWriter stores only the context path. TTAS pairs share a
        # basename, e.g. audio/x.wav and speech/x.wav, rooted in dataset_root.
        context, reference = _ROLE_FIELDS[resolved_direction]
        if row.get("prompt_field") != context or not isinstance(row.get("prompt"), str):
            raise ManifestError(f"expected cosynth prompt_field={context}")
        source = {context: row["prompt"], reference: f"{reference.removesuffix('_file')}/{sample_id}.wav"}
    if output is None and "output_file" in row:
        output = {"file": row["output_file"]}
    if not isinstance(source, dict):
        raise ManifestError("missing input object")
    if not isinstance(output, dict):
        raise ManifestError("missing output object")

    generated_value = next(
        (output[k] for k in _OUTPUT_FILE_KEYS if isinstance(output.get(k), str) and output[k]),
        None,
    )
    if generated_value is None:
        raise ManifestError("output has no audio_file/speech_file")
    generated = _resolve(generated_value, base=manifest_dir)

    context_field, reference_field = _ROLE_FIELDS[resolved_direction]
    context_value = source.get(context_field)
    if not isinstance(context_value, str) or not context_value:
        raise ManifestError(f"input.{context_field} (context clip) is missing")
    input_audio = _resolve_dataset(context_value, dataset_root)

    reference_value = source.get(reference_field)
    reference_audio = (
        _resolve_dataset(reference_value, dataset_root)
        if isinstance(reference_value, str) and reference_value
        else None
    )

    if require_files:
        for role, file in (("generated", generated), ("input", input_audio), ("reference", reference_audio)):
            if file is not None and not file.is_file():
                raise ManifestError(f"{role} file does not exist: {file}")

    return EvalItem(
        sample_id=sample_id,
        system_id=system_id,
        direction=resolved_direction,
        input_audio=input_audio,
        generated_audio=generated,
        reference_audio=reference_audio,
        speech_text=_text(source, ("speech_text",)),
        audio_caption=_text(source, ("audio_cap", "audio_caption")),
        generated_text=_text(output, _OUTPUT_TEXT_KEYS) or _chosen_text(row, resolved_direction),
    )


def _chosen_text(row: dict, direction: str) -> str | None:
    """Intended words of the chosen utterance, never the ASR measurement or reference."""
    extra = row.get("model_extra")
    if direction == "a2s" and isinstance(extra, dict):
        texts, idx = extra.get("texts"), extra.get("chosen")
        if isinstance(texts, list) and type(idx) is int and 0 <= idx < len(texts):
            return _text({"text": texts[idx]}, ("text",))
    return None


def _row_direction(row: dict) -> str | None:
    directions = {
        _STAGE_TO_DIRECTION[field.lower()]
        for field in (row.get("direction"), row.get("stage"), row.get("task"))
        if isinstance(field, str) and field.lower() in _STAGE_TO_DIRECTION
    }
    if len(directions) > 1:
        raise ManifestError("conflicting row direction, stage or task")
    return next(iter(directions), None)


def _resolve(value: str, *, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _resolve_dataset(value: str, dataset_root: Path | None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if dataset_root is None:
        raise ManifestError(f"relative dataset path {value!r} requires dataset_root")
    return dataset_root / path


def _text(source: dict, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = source.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None
