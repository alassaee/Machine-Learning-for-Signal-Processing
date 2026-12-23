"""Shared fixtures: tiny WAV files and schema-v1 manifests on disk."""

from __future__ import annotations

import json
import os
import wave
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def write_wav(path: Path, *, seconds: float = 0.05, sample_rate: int = 16_000, value: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * sample_rate)
    frame = int(value).to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(frame * n)
    return path


def export_row(sample_id: str, *, stage: str = "s2a", status: str = "success", index: int = 0) -> dict:
    """A row shaped exactly like SALM-model's export_eval_manifest.py output."""
    return {
        "schema_version": 1,
        "row_index": index,
        "sample_id": sample_id,
        "stage": stage,
        "model": "salm_audioldm_whisper",
        "status": status,
        "input": {
            "source_sample_id": sample_id,
            "audio_cap": f"caption {sample_id}",
            "audio_caption": f"caption {sample_id}",
            "prompt": f"caption {sample_id}",
            "speech_text": f"utterance {sample_id}",
            "speech_file": f"speech/{sample_id}.wav",
            "audio_file": f"audio/{sample_id}.wav",
            "reference_audio_file": f"audio/{sample_id}.wav",
        },
        "output": {
            "type": "audio",
            "audio_file": f"outputs/{index:06d}_{sample_id}.wav",
            "sample_rate": 16000,
        },
        "timing": {"inference_seconds": None},
        "error": None,
    }


@pytest.fixture
def dataset(tmp_path: Path):
    """Factory: create dataset clips + a manifest dir with generated outputs."""

    def build(sample_ids, *, stage: str = "s2a", statuses=None, extra_rows=()):
        root = tmp_path / "ttas"
        run = tmp_path / "run"
        rows = []
        for i, sid in enumerate(sample_ids):
            status = (statuses or {}).get(sid, "success")
            write_wav(root / "speech" / f"{sid}.wav")
            write_wav(root / "audio" / f"{sid}.wav")
            row = export_row(sid, stage=stage, status=status, index=i)
            write_wav(run / row["output"]["audio_file"])
            rows.append(row)
        rows.extend(extra_rows)
        run.mkdir(parents=True, exist_ok=True)
        manifest = run / "manifest.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return manifest, root

    return build


def speechaudiolm_root() -> Path | None:
    candidate = Path(os.environ.get("SPEECHAUDIOLM_ROOT", REPO_ROOT.parent / "SpeechAudioLM"))
    marker = candidate / "scripts" / "run_geval_audio_qwen3_criterion.py"
    return candidate if marker.is_file() else None
