"""Encode held-out speech with WavLM. Reuse AudioLDM CLAP on exactly the same IDs.

Test includes the original TTAS split *before* applying either eligibility filter.
Training and validation retain the same IDs and order as the Whisper evaluator.
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.manifests import compat_half, read_jsonl
from cosynth.data.pairs import PairEmbeddings
from scripts.selector_experiment import save

ROOT = Path(__file__).resolve().parents[1]

PILOT = ROOT / "outputs/local_pilot"
MODEL_SHA = "fdee460e529396ddb2f8c8e8ce0ad74cfb747b726bc6f612e666c7c1e1963c9d"


def raw_ids(root, split):
    pairs = read_jsonl(root / "source" / f"ttas_{split}.jsonl")
    ids = [Path(r["audio_file"]).stem for r in pairs]
    if len(set(ids)) != len(ids) or ids != [Path(r["speech_file"]).stem for r in pairs]:
        raise ValueError(f"Duplicate or unpaired TTAS IDs in {split}")
    return ids


def verify_ids(train, selection, val, test):
    for values in (train, selection, val, test):
        if not values or len(values) != len(set(values)):
            raise ValueError("Empty or duplicate sample IDs")
    if len(set(train + selection + val + test)) != sum(map(len, (train, selection, val, test))):
        raise ValueError("Overlap between splits or training halves")
    if any(compat_half(key) != "f_eval" for key in train) or any(
        compat_half(key) != "f" for key in selection
    ):
        raise ValueError("Incorrect compatibility split")


def wavlm_features(encoder, paths, batch, title):
    # Sort by file size to limit padding. Restore the manifest order before saving.
    order = sorted(range(len(paths)), key=lambda i: paths[i].stat().st_size)
    vectors = []
    start = time.monotonic()
    with ThreadPoolExecutor(4) as workers:
        for i in range(0, len(paths), batch):
            waves = list(workers.map(lambda j: load_mono(paths[j], 16000), order[i : i + batch]))
            # Avoid hundreds of different convolution sizes in the CUDA allocator.
            # Padding stays masked in the transformer and in the pooling step.
            size = min(len(waves), max(1, 64 * 16000 // max(map(len, waves))))
            features = torch.cat(
                [encoder(waves[j : j + size], pad_to_multiple_of=8000)[0] for j in range(0, len(waves), size)]
            )
            if torch.cuda.is_available() and torch.cuda.memory_reserved() > 3 * 1024**3:
                torch.cuda.empty_cache()
            if features.shape != (len(waves), 2048) or not torch.isfinite(features).all():
                raise ValueError(f"Invalid WavLM features in {title} at {i}")
            vectors.append(features)
            if i % (batch * 25) == 0 or i + batch >= len(paths):
                print(
                    title,
                    min(i + batch, len(paths)),
                    "/",
                    len(paths),
                    round(time.monotonic() - start, 1),
                    "s",
                    round(torch.cuda.memory_reserved() / 1e6),
                    "MB reserved",
                    flush=True,
                )
    return torch.cat(vectors)[torch.argsort(torch.tensor(order))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=PILOT / "wavlm_large")
    p.add_argument("--out", type=Path, default=PILOT / "wavlm_eval")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.batch < 1:
        p.error("Invalid batch size")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.set_num_threads(3)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.7)
    torch.manual_seed(42)
    cfg = load_config()
    cache = Path(cfg.paths.cache) / "embeddings"
    root = Path(cfg.paths.data) / "manifests"
    ttas = Path(cfg.paths.ttas)
    with (args.model / "pytorch_model.bin").open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("Expected microsoft/wavlm-large c1423ed")
    inputs = {name: PairEmbeddings.load(cache / f"all_{name}.pt") for name in ("train_f_eval", "val", "test")}
    selection = PairEmbeddings.load(cache / "all_train_f.pt").sample_ids
    ids = {name: data.sample_ids for name, data in inputs.items()}
    ids["test"] = raw_ids(root, "test")
    verify_ids(ids["train_f_eval"], selection, ids["val"], ids["test"])
    for name, data in inputs.items():
        split = name.split("_")[0]
        expected = {
            row["sample_id"] for d in ("a2s", "s2a") for row in read_jsonl(root / d / f"{split}.jsonl")
        }
        actual = data.sample_ids + (selection if split == "train" else [])
        if (
            len(actual) != len(expected)
            or set(actual) != expected
            or not expected <= set(raw_ids(root, split))
        ):
            raise ValueError(f"{name} does not match TTAS")
    args.out.mkdir(parents=True, exist_ok=True)
    settings = dict(
        model_sha256=MODEL_SHA,
        device=args.device,
        batch=args.batch,
        counts={k: len(v) for k, v in ids.items()},
        overlap=0,
        pad_multiple=8000,
        id_sha256={k: hashlib.sha256("\n".join(v).encode()).hexdigest() for k, v in ids.items()},
    )
    print(settings, flush=True)
    plan = args.out / "cache_plan.json"
    if plan.exists() and json.loads(plan.read_text()) != settings:
        raise ValueError("Different settings in output, use a new directory")
    save(plan, settings)
    from cosynth.embeddings.wavlm import WavLMSpeechEncoder

    dtype = torch.float16 if args.device == "cuda" else torch.float32
    encoder = WavLMSpeechEncoder(str(args.model), args.device, dtype)
    for name, keys in ids.items():
        dst = args.out / f"{name}.pt"
        if dst.exists():
            if PairEmbeddings.load(dst).sample_ids != keys:
                raise ValueError("Wrong cache order")
            continue
        speech = wavlm_features(encoder, [ttas / "speech" / f"{key}.wav" for key in keys], args.batch, name)
        data = inputs[name]
        if name == "test":
            del encoder
            gc.collect()
            torch.cuda.empty_cache()
            from scripts.selector_experiment import encode

            cached = set(data.sample_ids)
            missing = [key for key in keys if key not in cached]
            if missing:
                audio = encode(
                    cfg.paths.clap_audioldm,
                    [ttas / "audio" / f"{k}.wav" for k in missing],
                    args.out / "extra_ambience.pt",
                    args.device,
                    args.batch,
                )
                bank = dict(zip(data.sample_ids + missing, torch.cat([data.ambience, audio]), strict=True))
                ambience = torch.stack([bank[key] for key in keys])
            else:
                ambience = data.select(keys).ambience
        else:
            ambience = data.ambience
        if not torch.isfinite(ambience).all() or len(ambience) != len(speech):
            raise ValueError("Invalid CLAP data")
        temp = dst.with_suffix(".tmp")
        PairEmbeddings(keys, speech, ambience).save(temp)
        temp.replace(dst)
        print("Saved", dst, flush=True)


if __name__ == "__main__":
    main()
