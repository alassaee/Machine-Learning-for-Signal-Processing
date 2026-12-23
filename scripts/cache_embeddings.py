import argparse
import sys
import time
from pathlib import Path

import torch

from cosynth.config import load_config
from cosynth.data.manifests import DIRECTIONS, SPLITS, compat_half, read_jsonl, write_jsonl
from cosynth.embeddings.cache import SAMPLE_RATE, build_pair_embeddings, combine_speech_encoders
from cosynth.embeddings.clap import ClapEmbedder
from cosynth.embeddings.wavlm import WavLMSpeechEncoder
from cosynth.embeddings.whisper import WhisperSpeechEncoder
from cosynth.eval.wer import word_error_rate


def manifest_rows(manifests: Path, direction: str, split: str) -> list[dict]:
    if direction != "all":
        return read_jsonl(manifests / direction / f"{split}.jsonl")
    rows = {}
    for name in DIRECTIONS:
        for row in read_jsonl(manifests / name / f"{split}.jsonl"):
            rows.setdefault(row["sample_id"], row)
    return list(rows.values())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=[*DIRECTIONS, "all"], default="s2a")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--half", choices=["f", "f_eval"], default=None)
    parser.add_argument("--speech-encoder", choices=["whisper", "wavlm"], default="whisper")
    parser.add_argument("--speech-dir", default=None)
    parser.add_argument("--audio-dir", default=None)
    parser.add_argument("--only-available", action="store_true")
    parser.add_argument("--name", default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("embeddings", overrides=args.overrides)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    speech_dir = Path(args.speech_dir or Path(cfg.paths.ttas) / "speech")
    audio_dir = Path(args.audio_dir or Path(cfg.paths.ttas) / "audio")

    rows = manifest_rows(Path(cfg.paths.data) / "manifests", args.direction, args.split)
    if args.half:
        rows = [row for row in rows if compat_half(row["sample_id"]) == args.half]
    if args.only_available:
        rows = [
            row
            for row in rows
            if (speech_dir / f"{row['sample_id']}.wav").exists()
            and (audio_dir / f"{row['sample_id']}.wav").exists()
        ]
    if not rows:
        print(f"no pairs found for {args.direction}/{args.split} in {speech_dir} and {audio_dir}")
        return 1
    print(f"{len(rows)} pairs  speech from {speech_dir}  ambience from {audio_dir}  device {device}")

    e = cfg.embeddings
    dtype = getattr(torch, e.whisper_dtype) if device == "cuda" else torch.float32
    clap = ClapEmbedder(cfg.paths.clap_audioldm, device)
    if args.speech_encoder == "whisper":
        whisper = WhisperSpeechEncoder(cfg.models.whisper, device, dtype, e.language, e.max_new_tokens)
        encode_speech = combine_speech_encoders(whisper, clap.embed_text)
    else:
        encode_speech = WavLMSpeechEncoder(cfg.models.wavlm, device, dtype)
    started = time.perf_counter()
    pairs, records = build_pair_embeddings(
        rows,
        speech_dir,
        audio_dir,
        encode_speech,
        lambda waves: clap.embed_audio(waves, SAMPLE_RATE),
        batch_size=e.batch_size,
        log=lambda line: print(line, flush=True),
    )

    suffix = "wavlm" if args.speech_encoder == "wavlm" else None
    name = args.name or "_".join(filter(None, [args.direction, args.split, args.half, suffix]))
    output = Path(cfg.paths.cache) / "embeddings"
    pairs.save(output / f"{name}.pt")
    print(f"speech {tuple(pairs.speech.shape)}  ambience {tuple(pairs.ambience.shape)}")
    if args.speech_encoder == "whisper":
        write_jsonl(records, output / f"{name}_transcripts.jsonl")
        wer = word_error_rate([r["speech_text"] for r in records], [r["transcript"] for r in records])
        print(f"Whisper WER {wer:.3f}")
    print(f"{time.perf_counter() - started:.0f} s, saved to {output / name}.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
