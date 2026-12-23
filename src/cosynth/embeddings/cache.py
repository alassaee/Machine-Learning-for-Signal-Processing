from collections.abc import Callable
from pathlib import Path

import torch

from cosynth.data.audio import load_mono
from cosynth.data.pairs import PairEmbeddings

SAMPLE_RATE = 16000

SpeechEncoder = Callable[[list[torch.Tensor]], tuple[torch.Tensor, list[str]]]
AmbienceEncoder = Callable[[list[torch.Tensor]], torch.Tensor]


def combine_speech_encoders(
    whisper: SpeechEncoder, embed_text: Callable[[list[str]], torch.Tensor]
) -> SpeechEncoder:
    def encode(waveforms: list[torch.Tensor]) -> tuple[torch.Tensor, list[str]]:
        pooled, transcripts = whisper(waveforms)
        return torch.cat([pooled.cpu(), embed_text(transcripts).cpu()], dim=-1), transcripts

    return encode


def build_pair_embeddings(
    rows: list[dict],
    speech_dir: str | Path,
    audio_dir: str | Path,
    encode_speech: SpeechEncoder,
    encode_ambience: AmbienceEncoder,
    batch_size: int = 8,
    log: Callable[[str], None] = print,
) -> tuple[PairEmbeddings, list[dict]]:
    speech, ambience, records = [], [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        speech_waves = [load_mono(Path(speech_dir) / f"{row['sample_id']}.wav", SAMPLE_RATE) for row in batch]
        ambience_waves = [
            load_mono(Path(audio_dir) / f"{row['sample_id']}.wav", SAMPLE_RATE) for row in batch
        ]
        features, transcripts = encode_speech(speech_waves)
        speech.append(features.cpu())
        ambience.append(encode_ambience(ambience_waves).cpu())
        records += [
            {"sample_id": row["sample_id"], "transcript": text, "speech_text": row.get("speech_text", "")}
            for row, text in zip(batch, transcripts)
        ]
        log(f"{start + len(batch)}/{len(rows)}")
    pairs = PairEmbeddings(
        [record["sample_id"] for record in records], torch.cat(speech), torch.cat(ambience)
    )
    return pairs, records
