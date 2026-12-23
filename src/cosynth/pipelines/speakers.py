import json
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile
import torch

from cosynth.data.manifests import read_jsonl


def load_voice_bank(
    sample_ids: list[str], split_file: str | Path, speech_dir: str | Path
) -> list[tuple[str, str]]:
    texts = {Path(row["speech_file"]).stem: row["speech_text"].strip() for row in read_jsonl(split_file)}
    missing = [sample_id for sample_id in sample_ids if sample_id not in texts]
    if missing:
        raise ValueError(f"voice ids not found in {split_file}: {missing[:5]}")
    return [(str(Path(speech_dir) / f"{sample_id}.wav"), texts[sample_id]) for sample_id in sample_ids]


class CosyVoiceSpeaker:
    def __init__(
        self,
        model_dir: str | Path,
        source_dir: str | Path,
        voices: list[tuple[str, str]],
        python: str | Path | None = None,
        device: str = "cuda",
    ):
        command = [
            str(python or sys.executable),
            "-I",
            str(Path(__file__).with_name("cosyvoice_worker.py")),
            "--model-dir",
            str(model_dir),
            "--source-dir",
            str(source_dir),
        ]
        if device.startswith("cuda"):
            command.append("--fp16")
        self.voices = voices
        self.failures: list[str] = []
        self.workdir = tempfile.TemporaryDirectory(prefix="cosyvoice_")
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
        )
        self._sample_rate = int(self._receive()["sample_rate"])

    def _receive(self) -> dict:
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"the CosyVoice worker stopped with code {self.process.wait()}")
        message = json.loads(line)
        if "error" in message:
            raise RuntimeError(f"CosyVoice failed: {message['error']}")
        return message

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def __call__(self, texts: list[str], voices: list[int]) -> list[torch.Tensor]:
        waveforms = []
        for k, (text, voice) in enumerate(zip(texts, voices)):
            if not text.strip():
                waveforms.append(torch.zeros(self.sample_rate // 10))
                continue
            reference_path, reference_text = self.voices[voice % len(self.voices)]
            output = Path(self.workdir.name) / f"{k}.wav"
            request = {
                "text": text,
                "prompt_text": f"You are a helpful assistant.<|endofprompt|>{reference_text}",
                "prompt_wav": reference_path,
                "output": str(output),
            }
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            try:
                self._receive()
            except RuntimeError as error:
                if self.process.poll() is not None:
                    raise
                print(f"warning: silence instead of {text!r}: {error}", file=sys.stderr, flush=True)
                self.failures.append(text)
                waveforms.append(torch.zeros(self.sample_rate // 10))
                continue
            data, _ = soundfile.read(output, dtype="float32", always_2d=True)
            waveforms.append(torch.from_numpy(data).mean(dim=1))
        return waveforms

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait(timeout=120)
        self.workdir.cleanup()
