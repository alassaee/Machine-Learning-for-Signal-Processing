import json
from pathlib import Path

import soundfile
import torch

from cosynth.data.manifests import write_jsonl


class GenerationWriter:
    def __init__(self, root: str | Path, *, model: str, task: str, dataset: str, split: str, split_file: str, sample_rate: int):
        self.root = Path(root)
        self.fields = {"model": model, "task": task, "dataset": dataset, "split": split, "split_file": split_file}
        self.sample_rate = sample_rate
        self.records: list[dict] = []
        (self.root / "audio").mkdir(parents=True, exist_ok=True)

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
        self.records.append(
            {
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
        )

    def close(self, summary: dict | None = None) -> None:
        write_jsonl(self.records, self.root / "manifest.jsonl")
        content = {**self.fields, "count": len(self.records), **(summary or {})}
        (self.root / "summary.json").write_text(json.dumps(content, indent=2), encoding="utf-8")
