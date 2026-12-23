import json
from pathlib import Path

import soundfile
import torch

from cosynth.data.manifests import read_jsonl, write_jsonl


class GenerationWriter:
    def __init__(
        self,
        root: str | Path,
        *,
        model: str,
        task: str,
        dataset: str,
        split: str,
        split_file: str,
        sample_rate: int,
        resume: bool = False,
    ):
        self.root = Path(root)
        self.fields = {
            "model": model,
            "task": task,
            "dataset": dataset,
            "split": split,
            "split_file": split_file,
        }
        self.sample_rate = sample_rate
        self.manifest = self.root / "manifest.jsonl"
        self.records: list[dict] = read_jsonl(self.manifest) if resume and self.manifest.exists() else []
        (self.root / "audio").mkdir(parents=True, exist_ok=True)
        write_jsonl(self.records, self.manifest)

    @property
    def done(self) -> set[str]:
        return {record["sample_id"] for record in self.records}

    def add(
        self,
        *,
        row_index: int,
        sample_id: str,
        prompt_field: str,
        prompt: str,
        waveform: torch.Tensor,
        candidates: list[torch.Tensor] | None = None,
        extra: dict | None = None,
    ) -> None:
        output_file = f"audio/{sample_id}.wav"
        soundfile.write(self.root / output_file, waveform.cpu().numpy(), self.sample_rate)
        candidate_files = []
        for k, candidate in enumerate(candidates or []):
            path = f"candidates/{sample_id}_{k}.wav"
            (self.root / "candidates").mkdir(exist_ok=True)
            soundfile.write(self.root / path, candidate.cpu().numpy(), self.sample_rate)
            candidate_files.append(path)
        record = {
            **self.fields,
            "prompt_field": prompt_field,
            "row_index": row_index,
            "sample_id": sample_id,
            "prompt": prompt,
            "output_file": output_file,
            "sample_rate": self.sample_rate,
            "source": "cosynth",
            "model_extra": {**(extra or {}), "candidate_files": candidate_files},
        }
        self.records.append(record)
        write_jsonl([record], self.manifest, append=True)

    def close(self, summary: dict | None = None) -> None:
        write_jsonl(self.records, self.manifest)
        content = {**self.fields, "count": len(self.records), **(summary or {})}
        (self.root / "summary.json").write_text(json.dumps(content, indent=2), encoding="utf-8")
