import argparse
import json
import sys
import time
from pathlib import Path

import soundfile
import torch

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.manifests import DIRECTIONS, SPLITS, read_jsonl
from cosynth.embeddings.clap import ClapEmbedder
from cosynth.pipelines.audioldm import load_audioldm

SAMPLE_RATE = 16000


def generate(pipe, args, seed: int, prompts=None, embeds=None) -> list[torch.Tensor]:
    count = len(prompts) if prompts is not None else len(embeds)
    waveforms = []
    for start in range(0, count, args.batch_size):
        end = min(start + args.batch_size, count)
        generators = [torch.Generator(pipe.device).manual_seed(seed + i) for i in range(start, end)]
        condition = (
            {"prompt": prompts[start:end]} if prompts is not None else {"prompt_embeds": embeds[start:end]}
        )
        audios = pipe(
            **condition,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            audio_length_in_s=args.seconds,
            generator=generators,
        ).audios
        waveforms += [torch.from_numpy(audio).float() for audio in audios]
    return waveforms


def save(waveforms: list[torch.Tensor], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for index, waveform in enumerate(waveforms):
        soundfile.write(directory / f"{index:02d}.wav", waveform.numpy(), SAMPLE_RATE)


def match_scores(outputs: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    similarity = outputs @ targets.T
    count = len(targets)
    others = ~torch.eye(count, dtype=torch.bool, device=similarity.device)
    hits = similarity.argmax(dim=1) == torch.arange(count, device=similarity.device)
    return {
        "cos_target": round(similarity.diag().mean().item(), 4),
        "cos_other": round(similarity[others].mean().item(), 4),
        "recall_at_1": round(hits.float().mean().item(), 4),
    }


def captions_for(manifests: Path, sample_ids: list[str]) -> list[str] | None:
    known = {
        row["sample_id"]: row["audio_cap"]
        for direction in DIRECTIONS
        for split in SPLITS
        for row in read_jsonl(manifests / direction / f"{split}.jsonl")
    }
    return [known[sample_id] for sample_id in sample_ids] if all(s in known for s in sample_ids) else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-clips", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--references", default=None)
    parser.add_argument("--run-name", default="generated_references")
    args = parser.parse_args()

    if args.n_clips < 2:
        parser.error("--n-clips must be at least 2 to compare matched and shuffled clips")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    cfg = load_config()
    device = cfg.device if torch.cuda.is_available() else "cpu"
    output = Path(cfg.paths.outputs) / "oracle_check" / args.run_name
    manifests = Path(cfg.paths.data) / "manifests"
    if args.references:
        paths = sorted(Path(args.references).glob("*.wav"))[: args.n_clips]
        if len(paths) < 2:
            parser.error("--references must contain at least two WAV files")
        sample_ids = [path.stem for path in paths]
        captions = captions_for(manifests, sample_ids)
    else:
        rows = read_jsonl(manifests / "s2a" / "val.jsonl")
        if len(rows) < args.n_clips:
            parser.error(f"Requested {args.n_clips} clips but validation has only {len(rows)}")
        stride = len(rows) // args.n_clips
        selected = rows[::stride][: args.n_clips]
        sample_ids = [row["sample_id"] for row in selected]
        captions = [row["audio_cap"] for row in selected]

    pipe = load_audioldm(cfg.models.audioldm, device)
    audioldm_clap = ClapEmbedder(cfg.paths.clap_audioldm, device)
    laion_clap = ClapEmbedder(cfg.models.clap_laion, device)
    started = time.perf_counter()
    if args.references:
        references = [load_mono(path, SAMPLE_RATE) for path in paths]
    else:
        references = generate(pipe, args, args.seed, prompts=captions)
    output.mkdir(parents=True, exist_ok=True)
    clip_captions = captions or [None] * len(sample_ids)
    index = [
        {"file": f"{i:02d}.wav", "sample_id": sample_id, "caption": caption}
        for i, (sample_id, caption) in enumerate(zip(sample_ids, clip_captions))
    ]
    (output / "clips.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    save(references, output / "reference")

    target_audioldm = audioldm_clap.embed_audio(references, SAMPLE_RATE)
    target_laion = laion_clap.embed_audio(references, SAMPLE_RATE)
    seed = args.seed + 1000
    conditions = {
        "oracle_audioldm_clap": {"embeds": target_audioldm},
        "shuffled_audioldm_clap": {"embeds": target_audioldm.roll(1, dims=0)},
        "oracle_laion_clap": {"embeds": target_laion},
    }
    if captions:
        conditions = {"text": {"prompts": captions}, **conditions}

    results = {}
    for name, condition in conditions.items():
        waveforms = generate(pipe, args, seed, **condition)
        save(waveforms, output / name)
        results[name] = {
            "audioldm_clap": match_scores(audioldm_clap.embed_audio(waveforms, SAMPLE_RATE), target_audioldm),
            "laion_clap": match_scores(laion_clap.embed_audio(waveforms, SAMPLE_RATE), target_laion),
        }
        print(name, json.dumps(results[name]), flush=True)

    if captions:
        results["audio_vs_caption"] = {
            "audioldm_clap": match_scores(target_audioldm, audioldm_clap.embed_text(captions)),
            "laion_clap": match_scores(target_laion, laion_clap.embed_text(captions)),
        }
        print("audio_vs_caption", json.dumps(results["audio_vs_caption"]), flush=True)

    results["seconds_elapsed"] = round(time.perf_counter() - started, 1)
    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"elapsed {results['seconds_elapsed']} s, peak VRAM {results['peak_vram_gb']} GB, saved to {output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
