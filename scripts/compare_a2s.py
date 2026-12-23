import argparse
import json
import sys
from pathlib import Path

import torch

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.pairs import PairEmbeddings
from cosynth.embeddings.clap import ClapEmbedder
from cosynth.embeddings.whisper import WhisperSpeechEncoder
from cosynth.eval.retrieval import recall_among_candidates

SAMPLE_RATE = 16000


def parse_systems(values: list[str]) -> dict[str, str]:
    systems = {}
    for value in values:
        name, pattern = value.split("=", 1)
        systems[name] = pattern if "{id}" in pattern else str(Path(pattern) / "{id}.wav")
    return systems


def transcribe(
    whisper: WhisperSpeechEncoder, pattern: str, sample_ids: list[str], batch: int = 8
) -> tuple[list[str], list[float]]:
    texts, seconds = [], []
    for start in range(0, len(sample_ids), batch):
        waves = [
            load_mono(pattern.format(id=sample_id), SAMPLE_RATE)
            for sample_id in sample_ids[start : start + batch]
        ]
        seconds += [len(w) / SAMPLE_RATE for w in waves]
        texts += whisper(waves)[1]
    return texts, seconds


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--ambience-dir", default=None)
    parser.add_argument("--system", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_config()
    device = cfg.device if torch.cuda.is_available() else "cpu"
    sample_ids = PairEmbeddings.load(args.embeddings).sample_ids
    systems = parse_systems(args.system)

    whisper = WhisperSpeechEncoder(
        cfg.models.whisper, device, torch.float16 if device == "cuda" else torch.float32
    )
    transcripts, durations = {}, {}
    for name, pattern in systems.items():
        transcripts[name], durations[name] = transcribe(whisper, pattern, sample_ids)
    del whisper
    torch.cuda.empty_cache()

    ambience_dir = Path(args.ambience_dir or Path(cfg.paths.ttas) / "audio")
    ambience = [load_mono(ambience_dir / f"{sample_id}.wav", SAMPLE_RATE) for sample_id in sample_ids]
    scores = {
        name: {
            sample_id: {"transcript": text, "seconds": round(seconds, 2)}
            for sample_id, text, seconds in zip(sample_ids, transcripts[name], durations[name])
        }
        for name in systems
    }
    summary = {name: {"seconds": round(sum(durations[name]) / len(sample_ids), 2)} for name in systems}

    for judge, model_id in (
        ("audioldm_clap", cfg.paths.clap_audioldm),
        ("laion_clap", cfg.models.clap_laion),
    ):
        clap = ClapEmbedder(model_id, device)
        references = torch.cat(
            [clap.embed_audio(ambience[i : i + 16], SAMPLE_RATE) for i in range(0, len(ambience), 16)]
        )
        for name in systems:
            texts = transcripts[name]
            queries = torch.cat([clap.embed_text(texts[i : i + 64]) for i in range(0, len(texts), 64)])
            similarity = queries @ references.T
            own = similarity.diagonal()
            rank = (similarity > own[:, None]).sum(dim=1) + 1
            for sample_id, value in zip(sample_ids, own.tolist()):
                scores[name][sample_id][judge] = round(value, 4)
            summary[name][judge] = {
                "similarity": round(own.mean().item(), 4),
                "R@1": round((rank <= 1).float().mean().item(), 4),
                "R@10": round((rank <= 10).float().mean().item(), 4),
                "R@1/100": round(recall_among_candidates(queries, references, k=1), 4),
                "R@10/100": round(recall_among_candidates(queries, references, k=10), 4),
            }
        del clap
        torch.cuda.empty_cache()

    print(f"{'system':<24} {'seconds':>7}   {'AudioLDM CLAP':>30}   {'LAION CLAP':>30}")
    for name, values in summary.items():
        cells = [
            f"{values[j]['similarity']:.3f}  R@1 {values[j]['R@1']:.2f}  R@10 {values[j]['R@10']:.2f}"
            for j in ("audioldm_clap", "laion_clap")
        ]
        print(f"{name:<24} {values['seconds']:>7.1f}   {cells[0]:>30}   {cells[1]:>30}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"summary": summary, "scores": scores}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
