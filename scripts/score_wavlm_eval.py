"""Measure filter sensitivity on TTAS references and score fixed outputs with held-out WavLM."""

import argparse
import gc
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosynth.config import load_config
from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.eval.listening import load_listening_test
from cosynth.eval.retrieval import nearest_cosine, recall_among_candidates
from cosynth.eval.selector import compare_selections
from cosynth.eval.stats.bootstrap import bootstrap_ci
from cosynth.eval.stats.wilcoxon_holm import paired_wilcoxon_holm
from cosynth.models.compat import load_compat
from cosynth.models.selector import digest
from scripts.cache_wavlm_eval import MODEL_SHA, PILOT, wavlm_features
from scripts.score_compat_pilot import describe
from scripts.selector_experiment import SYSTEMS, K, encode, original_set, read, save


def selection_effect(values, kept, scored, *, seed=42, draws=10000):
    """Keep and total are nested. Resample the same original pairs for both means."""
    x = np.asarray(values, dtype=float)
    keep, rated = np.asarray(kept, dtype=bool), np.asarray(scored, dtype=bool)
    if (
        x.ndim != 1
        or not np.isfinite(x).all()
        or x.shape != keep.shape
        or x.shape != rated.shape
        or (keep & ~rated).any()
        or not keep.any()
        or keep.all()
    ):
        raise ValueError("Invalid scores or keep flags")

    def group(mask):
        return {"n": int(mask.sum()), "mean": float(x[mask].mean()) if mask.any() else None}

    def shift(mask):
        selected, data = keep[mask], x[mask]
        if selected.all():
            return {"delta": 0.0, "ci95": [0.0, 0.0]}
        rng = np.random.default_rng(seed)
        differences = []
        for start in range(0, draws, 100):
            idx = rng.integers(len(data), size=(min(draws - start, 100), len(data)))
            sample, take = data[idx], selected[idx]
            valid = take.any(1)
            differences.extend(
                (sample[valid] * take[valid]).sum(1) / take[valid].sum(1) - sample[valid].mean(1)
            )
        return {
            "delta": float(x[keep].mean() - data.mean()),
            "ci95": np.quantile(differences, [0.025, 0.975]).tolist(),
        }

    all_rows = np.ones(len(x), dtype=bool)
    return {
        "all": group(all_rows),
        "kept": group(keep),
        "excluded": group(~keep),
        "excluded_scored": group(~keep & rated),
        "unscored": group(~rated),
        "kept_minus_all": shift(all_rows),
        "kept_minus_all_scored": shift(rated),
    }


def filter_audit(cfg, data, model, out):
    root = Path(cfg.paths.data) / "manifests"
    ledger = root / "source/ttas_geval_audio_v6_eligibility_v2.jsonl"
    rows = [r for r in read_jsonl(ledger) if r["split"] == "test"]
    by_id = {r["sample_id"]: r for r in rows}
    if len(by_id) != len(rows) or set(data.sample_ids) != set(by_id) or len(by_id) != len(data):
        raise ValueError("Ledger does not match original TTAS test")
    values = model.score(data.speech, data.ambience).numpy()
    records = [{"sample_id": sid, "compat": float(v)} for sid, v in zip(data.sample_ids, values, strict=True)]
    report = {
        "ledger_sha256": digest(ledger),
        "seed": 42,
        "bootstrap": 10000,
        "metric": "calibrated WavLM vs AudioLDM CLAP on the original reference pair",
    }
    for d in ("a2s", "s2a"):
        flags = [by_id[k][d] for k in data.sample_ids]
        keep = [r["keep"] for r in flags]
        scored = [r["final_score"] is not None for r in flags]
        actual = [r["sample_id"] for r in read_jsonl(root / d / "test.jsonl")]
        if actual != [k for k, flag in zip(data.sample_ids, keep) if flag]:
            raise ValueError(f"Inconsistent {d} filter")
        report[d] = selection_effect(values, keep, scored)
        for rec, passed, rated in zip(records, keep, scored):
            rec[d] = {"keep": passed, "has_score": rated}
    write_jsonl(records, out / "reference_scores.jsonl")
    return report


def retrieval(cfg, data, wavlm):
    # Keep the exact same 100 candidates per query (seed 0) for both evaluators.
    source = PairEmbeddings.load(Path(cfg.paths.cache) / "embeddings/all_test.pt")
    other = load_compat(PILOT / "compat/f_eval_whisper/model.pt")
    reference = data.select(source.sample_ids)
    torch.testing.assert_close(reference.ambience, source.ambience)
    metrics = {"n": len(source), "seed": 0}
    for name, pairs, model in (("wavlm", reference, wavlm), ("whisper", source, other)):
        s, a = model.embed_speech(pairs.speech), model.embed_ambience(pairs.ambience)
        metrics[name] = {
            "speech_to_audio_R10_100": recall_among_candidates(s, a),
            "audio_to_speech_R10_100": recall_among_candidates(a, s),
        }
    return metrics


def selector_audit(cfg, data, model):
    """Re-evaluate previously fixed decisions without fitting or changing any selections."""
    cache = Path(cfg.paths.cache) / "embeddings"
    ids = PairEmbeddings.load(cache / "s2a_test.pt").sample_ids
    pairs = data.select(ids)
    directory = PILOT / "selector"
    files, baseline = original_set(Path(cfg.paths.outputs) / "generations", ids)
    if not (directory / "test.pt").is_file():
        raise FileNotFoundError("Run selector_experiment.py test first")
    # encode checks the cached file stamp including path, size and time for every candidate.
    vectors = encode(cfg.paths.clap_audioldm, files, directory / "test.pt", "cpu", 16)
    audio = vectors.reshape(len(SYSTEMS), len(ids), K, -1)
    train = PairEmbeddings.load(cache / "s2a_train.pt")
    if set(train.sample_ids) & set(ids):
        raise ValueError("Nearest-neighbour bank overlaps test")

    def novelty(x):
        distance = 1 - nearest_cosine(x, train.ambience, chunk=256)
        return {
            "mean": distance.mean().item(),
            "min": distance.min().item(),
            "median": distance.median().item(),
        }

    report = {"n_train": len(train), "reference_nn_distance": novelty(pairs.ambience)}
    for i, system in enumerate(SYSTEMS):
        choice_file = directory / f"{system}_choices.jsonl"
        records = read_jsonl(choice_file)
        if [r["sample_id"] for r in records] != ids:
            raise ValueError("Unexpected selector order")
        proposed = torch.tensor([r["chosen"] for r in records])
        for j, r in enumerate(records):
            if (
                r["prior"] != system
                or r["old_chosen"] != baseline[i, j]
                or r["chosen"] != int(np.argmax(r["scores"]))
                or len(r["scores"]) != K
                or Path(r["output_file"]).resolve() != files[(i * len(ids) + j) * K + r["chosen"]].resolve()
            ):
                raise ValueError("Inconsistent frozen choices")
        f = model.score(pairs.speech.repeat_interleave(K, dim=0), audio[i].flatten(0, 1)).view(len(ids), K)
        report[system] = {
            "compatibility": compare_selections(f, baseline[i], proposed),
            "baseline_nn_distance": novelty(audio[i, torch.arange(len(ids)), baseline[i]]),
            "proposed_nn_distance": novelty(audio[i, torch.arange(len(ids)), proposed]),
            "choices_sha256": digest(choice_file),
        }
    return report


def public_contrasts(records):
    """Seven paired comparisons on the public test sets, with a shared Holm correction."""
    groups = {}
    for r in records:
        values = groups.setdefault((r["direction"], r["system"]), {})
        if r["sample_id"] in values or not np.isfinite(r["matched"]):
            raise ValueError("Duplicate or invalid public scores")
        values[r["sample_id"]] = r["matched"]
    pairs = []
    for d, systems, baselines in (
        ("a2s", ["ours"], ["paper_cascade", "paper_flat", "paper_hierarchical"]),
        ("s2a", ["ours", "flow"], ["paper_cascade", "paper_direct"]),
    ):
        ids = sorted(groups[d, "reference"])
        for system in systems:
            for baseline in baselines:
                a, b = groups[d, system], groups[d, baseline]
                if len(ids) != 100 or sorted(a) != ids or sorted(b) != ids:
                    raise ValueError("Unpaired public data")
                pairs.append(
                    (f"{d}/{system}-{baseline}", np.array([a[i] for i in ids]), np.array([b[i] for i in ids]))
                )
    return [
        {**asdict(test), "mean_delta": asdict(bootstrap_ci(a - b, seed=42))}
        for test, (_, a, b) in zip(paired_wilcoxon_holm(pairs), pairs, strict=True)
    ]


def public_audit(cfg, model, args):
    """Score all public systems and the original six scenes per direction with their actual WAVs."""
    from cosynth.embeddings.wavlm import WavLMSpeechEncoder

    test = load_listening_test(cfg)
    ids = sorted(test.ids)
    if len(ids) != 100 or test.missing_files():
        raise ValueError("Expected all 100 public examples and all systems")
    paths = {}
    for d in ("a2s", "s2a"):
        folders = test.sources(d)
        paths[d] = {s: [folders[s] / f"{key}.wav" for key in ids] for s in test.systems(d)}
    if (
        test.sources("a2s")["input"] != test.sources("s2a")["reference"]
        or test.sources("s2a")["input"] != test.sources("a2s")["reference"]
    ):
        raise ValueError("Different input and reference sources")
    speech = [p for group in paths["a2s"].values() for p in group]
    ambience = [p for group in paths["s2a"].values() for p in group]
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    encoder = WavLMSpeechEncoder(str(args.model), args.device, dtype)
    voices = wavlm_features(encoder, speech, 16, "public")
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    sounds = encode(cfg.paths.clap_audioldm, ambience, args.out / "public_ambience.pt", args.device, 16)
    vectors = {
        "a2s": dict(zip(paths["a2s"], model.embed_speech(voices).split(len(ids)), strict=True)),
        "s2a": dict(zip(paths["s2a"], model.embed_ambience(sounds).split(len(ids)), strict=True)),
    }
    weight, bias = model.calibration
    report, records = {"study": test.study}, []
    for d, other in (("a2s", "s2a"), ("s2a", "a2s")):
        report[d] = {}
        subset = [ids.index(k) for direction, k in test.tasks if direction == d]
        for name, output in vectors[d].items():
            matrix = torch.sigmoid(weight * (output @ vectors[other]["reference"].T) + bias)
            block, samples = describe(matrix)
            report[d][name] = {"public": block, "pilot": describe(matrix[subset][:, subset])[0]}
            records.extend(
                {"direction": d, "system": name, "sample_id": k, **s}
                for k, s in zip(ids, samples, strict=True)
            )
    write_jsonl(records, args.out / "public_scores.jsonl")
    save(args.out / "public_contrasts.json", public_contrasts(records))
    return report


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=PILOT / "wavlm_large")
    p.add_argument("--out", type=Path, default=PILOT / "wavlm_eval")
    p.add_argument("--checkpoint", type=Path, default=PILOT / "compat/f_eval_wavlm/model.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--reference-only", action="store_true")
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.manual_seed(42)
    torch.set_num_threads(3)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.7)
    cfg = load_config("listening")
    data = PairEmbeddings.load(args.out / "test.pt")
    model = load_compat(args.checkpoint)
    if (
        read(args.out / "cache_plan.json")["model_sha256"] != MODEL_SHA
        or digest(args.model / "pytorch_model.bin") != MODEL_SHA
    ):
        raise ValueError("Mismatched WavLM model")
    report = {
        "checkpoint_sha256": digest(args.checkpoint),
        "encoder_sha256": MODEL_SHA,
        "filter": filter_audit(cfg, data, model, args.out),
        "retrieval": retrieval(cfg, data, model),
    }
    save(args.out / "reference_summary.json", report)
    print("Reference and filter metrics", report, flush=True)
    if not args.reference_only:
        report["selector"] = selector_audit(cfg, data, model)
        save(args.out / "selector_summary.json", report["selector"])
        print("Selector audit complete", flush=True)
        report["systems"] = public_audit(cfg, model, args)
        save(args.out / "summary.json", report)
        print("Saved", args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
