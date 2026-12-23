"""Render only MLP + Ridge on the matched50 S2A validation inputs, offline.

Run with no arguments for a new pilot. Use --resume to score completed WAVs
or export a completed run without overwriting existing results.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.eval.pipeline import load_systems
from cosynth.models.compat import load_compat
from cosynth.models.prior import load_prior
from scripts.compare_prior_variants import check_splits, fixed, ridge
from scripts.pilot_hybrid_audio import dump, score, snapshot, unload

ROOT = Path(__file__).resolve().parents[1]

PILOT = ROOT / "outputs/local_pilot"
OUT = PILOT / "ridge_audio"
NAME = "regression_ridge_50_50"
MANIFEST = PILOT / "ridge_manifests/s2a" / f"{NAME}.jsonl"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def matched(settings, val):
    expected = dict(
        split="s2a_val",
        seed=42,
        n=10,
        n_candidates=4,
        steps=50,
        guidance=3.0,
        seconds=10.0,
        sample_rate=16000,
        selector="f_es",
        render_seeds=list(range(1000, 1040)),
    )
    idx = torch.randperm(len(val), generator=torch.Generator().manual_seed(42))[:10]
    expected["ids"] = [val.sample_ids[i] for i in idx]
    if len(set(expected["ids"])) != 10 or any(settings.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible matched50 run or validation order")
    return {**expected, "model": NAME, "alpha": 1.0, "mlp_weight": 0.5}, idx


def predict(train, val, regression):
    """Fit from training data alone using the exact comparison preprocessing."""
    check_splits(train, val)
    std, mean = torch.std_mean(train.speech, dim=0)
    std.clamp_min_(1e-6)
    keys = (train.speech - mean).div_(std)
    keys.div_(keys.norm(dim=1, keepdim=True).clamp_min_(1e-12))
    queries = F.normalize((val.speech - mean) / std, dim=-1)
    linear = ridge(keys, F.normalize(train.ambience, dim=-1), queries, alpha=1.0)
    reg = regression.sample(val.speech, n_samples=1)[:, 0]
    return fixed(F.normalize(reg + linear, dim=-1))


def files(run, settings):
    return [run / NAME / f"{sid}_{j}.wav" for sid in settings["ids"] for j in range(settings["n_candidates"])]


def synthesize(model_id, vectors, settings, paths):
    from diffusers import AudioLDMPipeline
    from transformers import AutoTokenizer

    from cosynth.pipelines.audioldm import TOKENIZER_PROBE, TOKENIZER_PROBE_LENGTH, audioldm_renderer

    local = snapshot(model_id, "model_index.json")
    tokenizer = AutoTokenizer.from_pretrained(str(local / "tokenizer"), local_files_only=True)
    if len(tokenizer(TOKENIZER_PROBE)["input_ids"]) != TOKENIZER_PROBE_LENGTH:
        raise RuntimeError("Invalid local AudioLDM tokenizer")
    pipe = AudioLDMPipeline.from_pretrained(
        str(local), tokenizer=tokenizer, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    k = settings["n_candidates"]
    render = audioldm_renderer(pipe, settings["steps"], settings["guidance"], settings["seconds"], k)
    for i, vector in enumerate(vectors):
        start = i * k
        waves = render(vector, settings["render_seeds"][start : start + k])
        for path, wav in zip(paths[start : start + k], waves, strict=True):
            sf.write(path, wav.numpy(), settings["sample_rate"])
        print("Rendered", i + 1, "of", len(vectors), flush=True)


def evaluate(cfg, val, settings, paths):
    from cosynth.embeddings.clap import ClapEmbedder

    def embed(model, clips):
        rate = settings["sample_rate"]
        return torch.cat(
            [
                model.embed_audio([load_mono(p, rate) for p in clips[i : i + 8]], rate).cpu()
                for i in range(0, len(clips), 8)
            ]
        )

    n, k = len(val), settings["n_candidates"]
    audio = embed(ClapEmbedder(cfg.paths.clap_audioldm, "cuda"), paths)
    unload()
    compat = load_compat(Path(cfg.paths.outputs) / "compat/f_es/model.pt", "cpu")
    f = compat.score(val.speech.repeat_interleave(k, 0), audio).reshape(n, k)
    judge = ClapEmbedder(str(snapshot(cfg.models.clap_laion, "config.json")), "cuda")
    ref = embed(judge, [Path(cfg.paths.ttas) / "audio" / f"{sid}.wav" for sid in val.sample_ids])
    vectors = embed(judge, paths).reshape(n, k, -1)
    metrics = score(vectors, ref, f)
    return dict(
        mean={key: x.mean().item() for key, x in metrics.items()},
        per_sample={key: x.tolist() for key, x in metrics.items()},
        chosen=f.argmax(1).tolist(),
        f=f.tolist(),
        all_cosines=(vectors * ref[:, None]).sum(-1).tolist(),
    )


def export(run, settings, result, manifest, val_manifest, ttas):
    if manifest.exists():
        raise FileExistsError(manifest)
    sources = {row["sample_id"]: row for row in read_jsonl(val_manifest)}
    rows = []
    for sid, chosen, scores in zip(settings["ids"], result["chosen"], result["f"], strict=True):
        if len(scores) != 4 or chosen != scores.index(max(scores)):
            raise ValueError(f"Invalid f_es selection for {sid}")
        source = {
            key: str((ttas / sources[sid][key]).resolve(strict=True)) for key in ("speech_file", "audio_file")
        }
        clip = (run / NAME / f"{sid}_{chosen}.wav").resolve(strict=True)
        rows.append(
            dict(
                sample_id=sid,
                model=NAME,
                task="S2A",
                source=source,
                output_file=str(clip),
                study="validation-hybrid50-v1",
            )
        )
    write_jsonl(rows, manifest)
    return load_systems({NAME: manifest}, direction="s2a", dataset_root=None, require_files=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if MANIFEST.exists() or (OUT.exists() and not args.resume):
        parser.error("Existing pilot detected. Refusing to overwrite.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    cfg = load_config("prior", "s2a")
    val = PairEmbeddings.load(cfg.data.val)
    settings, idx = matched(read(PILOT / "hybrid_audio/matched50/settings.json"), val)
    paths = files(OUT, settings)
    if args.resume:
        if read(OUT / "settings.json") != settings or not all(p.is_file() for p in paths):
            parser.error("Resume requires matching settings and all 40 completed WAVs")
    else:
        reg = load_prior(Path(cfg.paths.outputs) / "priors/regression/model.pt", "cpu")
        vectors = predict(PairEmbeddings.load(cfg.data.train), val, reg)[idx]
        del reg
        OUT.mkdir(parents=True, exist_ok=False)
        (OUT / NAME).mkdir()
        dump(OUT / "settings.json", settings)
        synthesize(cfg.models.audioldm, vectors, settings, paths)
        unload()
    torch.set_num_threads(2)
    results = OUT / "results.json"
    if not results.exists():
        dump(results, {NAME: evaluate(cfg, val.subset(idx), settings, paths)})
        unload()
    result = read(results)[NAME]
    print(NAME, result["mean"], flush=True)
    panel = export(
        OUT,
        settings,
        result,
        MANIFEST,
        Path(cfg.paths.data) / "manifests/s2a/val.jsonl",
        Path(cfg.paths.ttas),
    )
    print(f"Verified {len(panel.systems[NAME])} items in {MANIFEST} after {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
