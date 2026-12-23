"""Sensitivity to S2A eligibility before synthesis on the entire original test split.

Compute each prediction once, then compare nested subsets. No rendering, tuning,
or use of reference ambience for candidate selection.
"""

import argparse
import gc
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosynth.config import load_config
from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.models.prior import load_prior
from cosynth.models.selector import digest
from scripts.cache_wavlm_eval import PILOT, raw_ids
from scripts.score_compat_pilot import encode_speech
from scripts.score_wavlm_eval import selection_effect
from scripts.selector_experiment import save


def full_speech(cfg, data, device, out):
    cached = PairEmbeddings.load(Path(cfg.paths.cache) / "embeddings/all_test.pt")
    shared = data.select(cached.sample_ids)
    torch.testing.assert_close(shared.ambience, cached.ambience)
    available = set(cached.sample_ids)
    missing = [k for k in data.sample_ids if k not in available]
    extra = out / "extra_whisper.pt"
    if not missing:
        return cached.select(data.sample_ids).speech
    if not extra.exists():
        from cosynth.embeddings.clap import ClapEmbedder

        paths = [Path(cfg.paths.ttas) / "speech" / f"{k}.wav" for k in missing]
        features, words = encode_speech(paths, device, 4, cfg)
        gc.collect()
        torch.cuda.empty_cache()
        clap = ClapEmbedder(cfg.paths.clap_audioldm, device)
        text = clap.embed_text(words).cpu()
        vectors = torch.cat([features, text], dim=1)
        if not torch.isfinite(vectors).all() or vectors.shape != (len(missing), cached.speech.shape[1]):
            raise ValueError("Invalid new speech features")
        torch.save(
            {
                "ids": missing,
                "speech": vectors,
                "model": cfg.models.whisper,
                "empty_transcripts": sum(not word for word in words),
            },
            extra,
        )
    fresh = torch.load(extra, map_location="cpu", weights_only=True)
    if fresh["ids"] != missing or fresh["model"] != cfg.models.whisper:
        raise ValueError("Changed input data")
    vectors = torch.cat([cached.speech, fresh["speech"]])
    bank = dict(zip(cached.sample_ids + missing, vectors, strict=True))
    return torch.stack([bank[k] for k in data.sample_ids])


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=PILOT / "wavlm_eval")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(3)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cfg = load_config("embeddings", "s2a")
    root = Path(cfg.paths.data) / "manifests"
    test = PairEmbeddings.load(args.out / "test.pt")
    if test.sample_ids != raw_ids(root, "test"):
        raise ValueError("Missing original test cases")
    if set(test.sample_ids) & set(raw_ids(root, "train") + raw_ids(root, "val")):
        raise ValueError("Test leakage")
    ledger = read_jsonl(root / "source/ttas_geval_audio_v6_eligibility_v2.jsonl")
    by_id = {r["sample_id"]: r["s2a"] for r in ledger if r["split"] == "test"}
    kept = [by_id[k]["keep"] for k in test.sample_ids]
    scored = [by_id[k]["final_score"] is not None for k in test.sample_ids]
    if [k for k, b in zip(test.sample_ids, kept) if b] != [
        r["sample_id"] for r in read_jsonl(root / "s2a/test.jsonl")
    ]:
        raise ValueError("Wrong retained subset")
    speech = full_speech(cfg, test, args.device, args.out)
    target = F.normalize(test.ambience, dim=-1)
    report = {
        "metric": "pre-synthesis cosine to reference in AudioLDM CLAP, mean over draws",
        "n": len(test),
        "seed": 42,
        "bootstrap": 10000,
        "batch": 128,
        "device": args.device,
    }
    details = [{"sample_id": k, "keep": b, "has_score": s} for k, b, s in zip(test.sample_ids, kept, scored)]
    for name in ("regression", "flow"):
        checkpoint = Path(cfg.paths.outputs) / "priors" / name / "model.pt"
        prior = load_prior(checkpoint, args.device)
        opts = {"n_samples": 1}
        if name == "flow":
            opts = dict(n_samples=4, steps=50, guidance=1.0)
        rng = torch.Generator(device=args.device).manual_seed(42)
        samples = torch.cat(
            [prior.sample(x.to(args.device), generator=rng, **opts).cpu() for x in speech.split(128)]
        )
        values = (samples * target[:, None, :]).sum(-1).mean(1).numpy()
        report[name] = dict(
            checkpoint_sha256=digest(checkpoint), options=opts, **selection_effect(values, kept, scored)
        )
        for rec, value in zip(details, values, strict=True):
            rec[name] = float(value)
        print(name, report[name], flush=True)
    write_jsonl(details, args.out / "prior_filter_scores.jsonl")
    save(args.out / "prior_filter.json", report)


if __name__ == "__main__":
    main()
