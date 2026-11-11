import sys
from pathlib import Path

import torch

from cosynth.data.manifests import read_jsonl


def load_voice_bank(sample_ids: list[str], split_file: str | Path, speech_dir: str | Path) -> list[tuple[str, str]]:
    texts = {Path(row["speech_file"]).stem: row["speech_text"].strip() for row in read_jsonl(split_file)}
    missing = [sample_id for sample_id in sample_ids if sample_id not in texts]
    if missing:
        raise ValueError(f"voice ids not found in {split_file}: {missing[:5]}")
    return [(str(Path(speech_dir) / f"{sample_id}.wav"), texts[sample_id]) for sample_id in sample_ids]


class CosyVoiceSpeaker:
    def __init__(self, model_dir: str | Path, source_dir: str | Path, voices: list[tuple[str, str]], device: str = "cuda"):
        for path in (Path(source_dir), Path(source_dir) / "third_party" / "Matcha-TTS"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        from cosyvoice.cli.cosyvoice import AutoModel

        self.model = AutoModel(model_dir=str(model_dir), fp16=device.startswith("cuda"))
        self.voices = voices

    @property
    def sample_rate(self) -> int:
        return int(self.model.sample_rate)

    def __call__(self, texts: list[str], voices: list[int]) -> list[torch.Tensor]:
        waveforms = []
        for text, voice in zip(texts, voices):
            reference_path, reference_text = self.voices[voice % len(self.voices)]
            chunks = [
                item["tts_speech"].detach().cpu()
                for item in self.model.inference_zero_shot(
                    text, f"You are a helpful assistant.<|endofprompt|>{reference_text}", reference_path, stream=False
                )
            ]
            waveforms.append(torch.cat(chunks, dim=1).mean(dim=0))
        return waveforms
