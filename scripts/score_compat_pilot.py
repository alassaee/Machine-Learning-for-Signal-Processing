"""Offline compatibility and speech-transcript CLAP checks for the shared pilot.

These are alignment metrics, not 1–5 ratings. Neither metric uses a listener's
responses. Negative controls pair each output with every *other* context from
the same direction. Each input carries equal weight in the summary.
"""

import argparse
import gc
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.eval.pipeline import load_systems, write_json
from cosynth.models.compat import load_compat


def load_study(root: Path):
    studies = set()
    groups = {}
    for direction in ("a2s", "s2a"):
        files = {p.stem: p for p in sorted((root / direction).glob("*.jsonl"))}
        if not files:
            raise ValueError(f"No listening manifests for {direction}")
        rows = {key: read_jsonl(path) for key, path in files.items()}
        studies.update(row.get("study") for records in rows.values() for row in records)
        systems = load_systems(files, direction=direction, dataset_root=None).systems
        n = len(systems["ground_truth"])
        if n < 2 or any(len(records) != n for records in rows.values()):
            raise ValueError(f"Missing or unpaired scenes in {direction}, or too few for controls")
        groups[direction] = systems
    if len(studies) != 1 or not all(studies):
        raise ValueError("Use manifests from one prepare_listening_panel.py study")
    return groups, studies.pop()


def clips(item):
    """The speech and ambience of a pair, in that order."""
    if item.direction == "a2s":
        return item.generated_audio, item.input_audio
    return item.input_audio, item.generated_audio


def batches(paths, size):
    for i in range(0, len(paths), size):
        yield [load_mono(p, 16000) for p in paths[i : i + size]]


def encode_speech(paths, device, batch_size, cfg):
    from cosynth.embeddings.whisper import WhisperSpeechEncoder

    dtype = getattr(torch, cfg.embeddings.whisper_dtype) if device == "cuda" else torch.float32
    model = WhisperSpeechEncoder(
        cfg.models.whisper, device, dtype, cfg.embeddings.language, cfg.embeddings.max_new_tokens
    )
    features, texts = [], []
    for waves in batches(paths, batch_size):
        states, words = model(waves)
        texts.extend(words)
        features.append(states)
        print(f"Whisper {len(texts)}/{len(paths)}", flush=True)
    return torch.cat(features), texts


def encode_clap(name, device, paths, texts, batch_size):
    from cosynth.embeddings.clap import ClapEmbedder

    model = ClapEmbedder(name, device)
    audio = torch.cat([model.embed_audio(waves, 16000).cpu() for waves in batches(paths, batch_size)])
    text = torch.cat(
        [model.embed_text(texts[i : i + batch_size]).cpu() for i in range(0, len(texts), batch_size)]
    )
    print(f"CLAP {name} {len(audio)} audio, {len(text)} text", flush=True)
    return audio, text


def describe(matrix):
    """Rows are outputs, columns are contexts. Row i belongs to context i."""
    n = len(matrix)
    if matrix.shape != (n, n) or n < 2 or not torch.isfinite(matrix).all():
        raise ValueError("Expected a finite square score matrix with at least two scenes")
    matched = matrix.diagonal()
    other = matrix[~torch.eye(n, dtype=torch.bool)].view(n, n - 1)
    control = other.mean(1)
    gap = matched - control
    # Ties earn half a point, including constant-score controls.
    wins = ((matched[:, None] > other).float() + (matched[:, None] == other).float() * 0.5).mean(1)
    columns = {"matched": matched, "other_context": control, "gap": gap, "pair_accuracy": wins}
    summary = {name: values.mean().item() for name, values in columns.items()}
    summary.update(n_scenes=n, n_positive_gap=int((gap > 0).sum()))
    return summary, [{name: values[i].item() for name, values in columns.items()} for i in range(n)]


def evaluate(groups, speech_idx, ambience_idx, matrices):
    records, summary = [], {}
    for direction, systems in groups.items():
        summary[direction] = {}
        for name, items in systems.items():
            speech, ambience = zip(*(clips(item) for item in items))
            s = [speech_idx[p] for p in speech]
            a = [ambience_idx[p] for p in ambience]
            block = summary[direction][name] = {}
            rows = [{"direction": direction, "system": name, "sample_id": item.sample_id} for item in items]
            for key, matrix in matrices.items():
                scores = matrix[s][:, a]
                block[key], values = describe(scores if direction == "a2s" else scores.T)
                for row, fields in zip(rows, values):
                    row[key] = fields
            records.extend(rows)
    return records, summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, default=Path("outputs/listening_panel"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/local_pilot/compat/f_eval_whisper/model.pt")
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/local_pilot/compat_pilot"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cfg = load_config("embeddings")
    groups, study = load_study(args.manifests)
    model = load_compat(args.checkpoint)
    speech, ambience = zip(
        *(clips(item) for systems in groups.values() for items in systems.values() for item in items)
    )
    speech_idx = {p: i for i, p in enumerate(sorted(set(speech)))}
    ambience_idx = {p: i for i, p in enumerate(sorted(set(ambience)))}
    print(f"Study {study}, {len(speech)} pairs on {args.device}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    features, texts = encode_speech(list(speech_idx), args.device, args.batch_size, cfg)
    gc.collect()
    torch.cuda.empty_cache()
    audio, text = encode_clap(
        cfg.paths.clap_audioldm, args.device, list(ambience_idx), texts, args.batch_size
    )
    gc.collect()
    torch.cuda.empty_cache()
    similarity = model.embed_speech(torch.cat([features, text], dim=-1)) @ model.embed_ambience(audio).T
    weight, bias = model.calibration
    compat = torch.sigmoid(weight * similarity + bias)
    audio, text = encode_clap(cfg.models.clap_laion, args.device, list(ambience_idx), texts, args.batch_size)
    records, summary = evaluate(groups, speech_idx, ambience_idx, {"compat": compat, "laion": text @ audio.T})
    write_jsonl(records, args.out / "scores.jsonl")
    write_json(
        args.out / "summary.json",
        {
            "study": study,
            "n_pairs": len(records),
            "n_speech": len(speech_idx),
            "n_ambience": len(ambience_idx),
            "empty_transcripts": sum(not t for t in texts),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "checkpoint": str(args.checkpoint),
            "speech": cfg.models.whisper,
            "laion": cfg.models.clap_laion,
            "seed": 42,
            "batch_size": args.batch_size,
            "device": args.device,
            "compat": "Whisper pooled states + AudioLDM CLAP transcript vs AudioLDM CLAP audio, calibrated f_eval",
            "laion_metric": "Cosine of LAION CLAP Whisper transcript and environment, both directions",
            "control": "Mean score on all other contexts in the same direction for each fixed output",
            "pair_accuracy": "Fraction of matched > other-context comparisons, ties scored 0.5",
            "systems": summary,
        },
    )
    print(
        f"Scored {len(records)} pairs, {sum(not t for t in texts)} empty transcripts. Results in {args.out}."
    )


if __name__ == "__main__":
    main()
