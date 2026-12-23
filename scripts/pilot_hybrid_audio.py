"""Matched-seed, validation-only WAV pilot for S2A priors (GPU, local caches).

Runs use a fresh directory for each set of WAVs. To rescore a previous run,
use its original --n, --steps, --seed and --out together with --score-only.
To export already scored clips for judges, supply --out RUN --export-manifests DIR.
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import soundfile as sf
import torch
import torch.nn.functional as F

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.models.compat import load_compat
from cosynth.models.prior import load_prior

ROOT = Path(__file__).resolve().parents[1]

VARIANTS = ("regression", "flow", "hybrid_50_50")


def snapshot(name, required):
    directory = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + name.replace("/", "--")) / "snapshots"
    matches = sorted(p.parent for p in directory.glob("*/" + required))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one local snapshot of {name} containing {required}, found {matches}")
    return matches[0]


def blend(reg, flow):
    if reg.shape != flow.shape:
        raise ValueError("Mismatched vectors")
    return dict(zip(VARIANTS, [reg, flow, F.normalize(reg + flow, dim=-1)]))


def score(embeddings, refs, scores):
    n, k, _ = embeddings.shape
    cos = (embeddings * refs[:, None]).sum(-1)
    choices = scores.argmax(1)
    pair = embeddings @ embeddings.transpose(1, 2)
    diversity = 1 - pair[:, ~torch.eye(k, dtype=torch.bool)].mean(1)
    return {
        "selected": cos[torch.arange(n), choices],
        "average": cos.mean(1),
        "best": cos.max(1).values,
        "first": cos[:, 0],
        "diversity": diversity,
    }


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def export_manifests(run: Path, dest: Path, val_manifest: Path, ttas: Path):
    """Use saved f_es choices and the original validation pairs, without model inference."""
    from cosynth.eval.pipeline import load_systems

    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    ids = settings["ids"]
    if settings["split"] != "s2a_val" or settings["selector"] != "f_es":
        raise ValueError("Expected a validation run with the f_es selector")
    sources = {row["sample_id"]: row for row in read_jsonl(val_manifest)}
    if len(set(ids)) != len(ids) or len(ids) != settings["n"] or set(ids) - sources.keys():
        raise ValueError("Invalid or missing validation IDs")
    study = f"validation-hybrid{settings['steps']}-v1"
    paths = {name: dest / "s2a" / f"{name}.jsonl" for name in VARIANTS}
    rows = {name: [] for name in VARIANTS}
    for name in VARIANTS:
        if paths[name].exists():
            raise FileExistsError(paths[name])
        data = results[name]
        for sid, chosen, values in zip(ids, data["chosen"], data["f"], strict=True):
            if len(values) != settings["n_candidates"] or chosen != values.index(max(values)):
                raise ValueError(f"Invalid f_es choice for {sid} in {name}")
            source = {
                field: str((ttas / sources[sid][field]).resolve(strict=True))
                for field in ("speech_file", "audio_file")
            }
            clip = (run / name / f"{sid}_{chosen}.wav").resolve(strict=True)
            rows[name].append(
                dict(sample_id=sid, model=name, task="S2A", source=source, output_file=str(clip), study=study)
            )
    for name, path in paths.items():
        write_jsonl(rows[name], path)
    return load_systems(paths, direction="s2a", dataset_root=None, require_files=True)


def unload():
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true")
    mode.add_argument("--export-manifests", type=Path, metavar="DIR")
    args = parser.parse_args()
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    cfg = load_config("s2a")
    s = cfg.s2a
    out = args.out or ROOT / "outputs/local_pilot/hybrid_audio" / f"matched{args.steps}"
    if args.export_manifests:
        val_manifest = Path(cfg.paths.data) / "manifests/s2a/val.jsonl"
        panel = export_manifests(out, args.export_manifests, val_manifest, Path(cfg.paths.ttas))
        print("Verified validation clips", {s: len(items) for s, items in panel.systems.items()})
        return
    n, k, rate = args.n, s.n_candidates, cfg.audio.sample_rate
    val = PairEmbeddings.load(Path(cfg.paths.cache) / "embeddings/s2a_val.pt")
    if not 1 <= n <= len(val) or args.steps < 1:
        parser.error("Invalid sample count or diffusion steps")
    idx = torch.randperm(len(val), generator=torch.Generator().manual_seed(args.seed))[:n]
    val = val.subset(idx)
    assert len(set(val.sample_ids)) == n
    model_root = Path(cfg.paths.outputs)
    seeds = [s.seed + i for i in range(n * k)]
    settings = dict(
        split="s2a_val",
        seed=args.seed,
        render_seeds=seeds,
        steps=args.steps,
        n=n,
        guidance=s.guidance,
        prior_steps=s.prior_steps,
        prior_guidance=s.prior_guidance,
        seconds=s.seconds,
        sample_rate=rate,
        ids=val.sample_ids,
        n_candidates=k,
        selector="f_es",
    )

    def path(name, pos):
        return out / name / f"{val.sample_ids[pos // k]}_{pos % k}.wav"

    def info(*msg):
        print(round(time.perf_counter() - t0, 1), *msg, flush=True)

    if not args.score_only:
        if out.exists():
            parser.error(f"{out} exists. Use a new --out to preserve the previous run.")
        out.mkdir(parents=True, exist_ok=False)
        dump(out / "settings.json", settings)
        for name in VARIANTS:
            (out / name).mkdir()
        speech = val.speech.cuda()
        reg = load_prior(model_root / "priors/regression/model.pt", "cuda").sample(speech, n_samples=k)
        flow = load_prior(model_root / "priors/flow/model.pt", "cuda").sample(
            speech,
            n_samples=k,
            steps=s.prior_steps,
            guidance=s.prior_guidance,
            generator=torch.Generator("cuda").manual_seed(args.seed),
        )
        predictors = blend(reg, flow)
        from diffusers import AudioLDMPipeline
        from transformers import AutoTokenizer

        from cosynth.pipelines.audioldm import TOKENIZER_PROBE, TOKENIZER_PROBE_LENGTH, audioldm_renderer

        local = snapshot(cfg.models.audioldm, "model_index.json")
        tokenizer = AutoTokenizer.from_pretrained(str(local / "tokenizer"), local_files_only=True)
        assert len(tokenizer(TOKENIZER_PROBE)["input_ids"]) == TOKENIZER_PROBE_LENGTH
        pipe = AudioLDMPipeline.from_pretrained(
            str(local), tokenizer=tokenizer, torch_dtype=torch.float16, local_files_only=True
        ).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        render = audioldm_renderer(pipe, args.steps, s.guidance, s.seconds, s.batch_size)
        info("Loaded", cfg.models.audioldm)
        for i in range(n):
            for name, x in predictors.items():
                for j, waveform in enumerate(render(x[i], seeds[i * k : (i + 1) * k])):
                    sf.write(path(name, k * i + j), waveform.numpy(), rate)
            info("Rendered", i + 1, "of", n)
        del pipe, render, predictors
        unload()
    elif json.loads((out / "settings.json").read_text()) != settings:
        raise ValueError("Scoring parameters mismatch")

    from cosynth.embeddings.clap import ClapEmbedder

    def embed(model, paths):
        return torch.cat(
            [
                model.embed_audio([load_mono(p, rate) for p in paths[i : i + 8]], rate).cpu()
                for i in range(0, len(paths), 8)
            ]
        )

    files = [path(name, i) for name in VARIANTS for i in range(k * n)]
    clap = ClapEmbedder(cfg.paths.clap_audioldm, "cuda")
    audio = embed(clap, files)
    del clap
    unload()
    compat = load_compat(model_root / "compat/f_es/model.pt", "cpu")
    scores = compat.score(val.speech.repeat_interleave(k, 0).repeat(len(VARIANTS), 1), audio).view(
        len(VARIANTS), n, k
    )
    info("Selected with f_es")
    judge = ClapEmbedder(str(snapshot(cfg.models.clap_laion, "config.json")), "cuda")
    ref = embed(judge, [Path(cfg.paths.ttas) / "audio" / f"{i}.wav" for i in val.sample_ids])
    embs = embed(judge, files).reshape(len(VARIANTS), n, k, -1)
    results = {}
    for name, vectors, f in zip(VARIANTS, embs, scores):
        metrics = score(vectors, ref, f)
        means = {key: x.mean().item() for key, x in metrics.items()}
        results[name] = dict(
            mean=means,
            per_sample={key: x.tolist() for key, x in metrics.items()},
            chosen=f.argmax(1).tolist(),
            f=f.tolist(),
            all_cosines=(vectors * ref[:, None]).sum(-1).tolist(),
        )
        info(name, means)
    dump(out / "results.json", results)


if __name__ == "__main__":
    main()
