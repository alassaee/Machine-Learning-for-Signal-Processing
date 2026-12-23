"""Offline paired flow/MLP renders for selector development, validation only."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosynth.config import load_config
from cosynth.data.pairs import PairEmbeddings
from cosynth.models.prior import load_prior
from scripts.pilot_hybrid_audio import dump, snapshot, unload

ROOT = Path(__file__).resolve().parents[1]

PILOT = ROOT / "outputs/local_pilot"
OUT = PILOT / "selector_dev"
SYSTEMS = ("flow", "regression")


def plan(val_ids, matched):
    excluded = set(matched["ids"])
    if (
        matched["split"] != "s2a_val"
        or len(excluded) != 10
        or not excluded.issubset(val_ids)
        or len(set(val_ids)) != len(val_ids)
    ):
        raise ValueError("Invalid validation IDs or matched50 run")
    pool = [sid for sid in val_ids if sid not in excluded]
    if len(pool) < 64:
        raise ValueError("Insufficient new validation IDs")
    seed = 714
    idx = torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))[:64]
    return dict(
        split="s2a_val",
        seed=seed,
        ids=[pool[i] for i in idx],
        n=64,
        n_candidates=4,
        render_seeds=list(range(714000, 714256)),
        steps=24,
        guidance=3.0,
        seconds=10.0,
        sample_rate=16000,
        prior_steps=50,
        prior_guidance=1.0,
        prior_device="cpu",
        prior_seed=seed,
        systems=list(SYSTEMS),
    )


def render_all(render, predictors, settings, out, start):
    k = settings["n_candidates"]
    for i, sid in enumerate(settings["ids"]):
        seeds = settings["render_seeds"][i * k : (i + 1) * k]
        for name in SYSTEMS:
            waves = render(predictors[name][i], seeds)
            for j, wave in zip(range(k), waves, strict=True):
                sf.write(out / name / f"{sid}_{j}.wav", wave.numpy(), settings["sample_rate"])
        if (i + 1) % 4 == 0 or i == 0:
            print(f"{time.monotonic() - start:.1f}s: {i + 1}/{settings['n']} pairs", flush=True)


def verify(out, settings):
    for name in SYSTEMS:
        expected = {
            out / name / f"{sid}_{j}.wav" for sid in settings["ids"] for j in range(settings["n_candidates"])
        }
        if set((out / name).glob("*.wav")) != expected:
            raise ValueError(f"Incomplete or unexpected WAVs in {name}")
        for path in expected:
            samples, rate = sf.read(path, dtype="float32")
            if (
                samples.ndim != 1
                or rate != settings["sample_rate"]
                or len(samples) != round(rate * settings["seconds"])
                or not np.isfinite(samples).all()
                or not samples.any()
            ):
                raise ValueError(f"Invalid audio: {path}")


@torch.inference_mode()
def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    if OUT.exists():
        raise FileExistsError(OUT)
    cfg = load_config("s2a")
    prior_root = Path(cfg.paths.outputs) / "priors"
    val = PairEmbeddings.load(Path(cfg.paths.cache) / "embeddings/s2a_val.pt")
    matched = json.loads((PILOT / "hybrid_audio/matched50/settings.json").read_text(encoding="utf-8"))
    settings = plan(val.sample_ids, matched)
    speech = val.select(settings["ids"]).speech
    del val
    k = settings["n_candidates"]
    predictors = {
        "flow": load_prior(prior_root / "flow/model.pt", "cpu").sample(
            speech,
            n_samples=k,
            steps=settings["prior_steps"],
            guidance=settings["prior_guidance"],
            generator=torch.Generator().manual_seed(settings["prior_seed"]),
        ),
        "regression": load_prior(prior_root / "regression/model.pt", "cpu").sample(speech, n_samples=k),
    }
    from diffusers import AudioLDMPipeline
    from transformers import AutoTokenizer

    from cosynth.pipelines.audioldm import TOKENIZER_PROBE, TOKENIZER_PROBE_LENGTH, audioldm_renderer

    local = snapshot(cfg.models.audioldm, "model_index.json")
    tokenizer = AutoTokenizer.from_pretrained(str(local / "tokenizer"), local_files_only=True)
    if len(tokenizer(TOKENIZER_PROBE)["input_ids"]) != TOKENIZER_PROBE_LENGTH:
        raise ValueError("Invalid local AudioLDM tokenizer")
    pipe = AudioLDMPipeline.from_pretrained(
        str(local), tokenizer=tokenizer, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    render = audioldm_renderer(pipe, settings["steps"], settings["guidance"], settings["seconds"], k)
    OUT.mkdir(parents=True, exist_ok=False)
    for name in SYSTEMS:
        (OUT / name).mkdir()
    dump(OUT / "settings.json", settings)
    print("Rendering 512 WAVs", flush=True)
    render_all(render, predictors, settings, OUT, started)
    del pipe, render
    unload()
    verify(OUT, settings)
    print(f"Verified all WAVs after {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
