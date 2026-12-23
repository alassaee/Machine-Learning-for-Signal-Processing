"""Corpus WER of chosen A2S text vs. its stored Whisper transcript."""

import json
from collections.abc import Iterable
from pathlib import Path

from cosynth.eval.wer import edit_distance, normalize_words


def native_wer(manifest: Path, sample_ids: Iterable[str]) -> dict | None:
    """Use only selected native rows. Paper manifests lack the intended text.

    Never substitute TTAS speech_text for the writer's intended utterance.
    Count an empty ASR transcript as deletions and report missing pairs separately.
    """
    required = set(sample_ids)
    seen = set()
    errors = words = included = 0
    native = False
    with Path(manifest).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status", "success") != "success":
                continue
            sample = row.get("sample_id")
            if sample not in required:
                continue
            if sample in seen:
                raise ValueError(f"duplicate sample_id {sample!r} in {manifest}")
            seen.add(sample)
            extra = row.get("model_extra")
            if not isinstance(extra, dict) or not {"texts", "transcripts"}.intersection(extra):
                continue
            native = True
            idx = extra.get("chosen")
            candidates = extra.get("texts")
            transcripts = extra.get("transcripts")
            if not (
                type(idx) is int
                and isinstance(candidates, list)
                and isinstance(transcripts, list)
                and 0 <= idx < min(len(candidates), len(transcripts))
            ):
                continue
            if not isinstance(candidates[idx], str) or not isinstance(transcripts[idx], str):
                continue
            target = normalize_words(candidates[idx])
            if not target:
                continue
            errors += edit_distance(target, normalize_words(transcripts[idx]))
            words += len(target)
            included += 1
    if not native:
        return None
    return {
        "wer": errors / words if words else None,
        "errors": errors,
        "reference_words": words,
        "n": included,
        "missing": len(required) - included,
    }
