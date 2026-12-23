"""Fit on S2A validation renders, then compare frozen choices to the stored f_es picks.

The test mode first chooses candidates using AudioLDM CLAP only, recording decisions
before loading any reference WAVs or LAION CLAP. It never writes in the source tree
of generated WAVs. See docs/SELECTEUR.md for commands.
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.manifests import read_jsonl, write_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.eval.selector import compare_selections
from cosynth.models.compat import load_compat
from cosynth.models.prior import load_prior
from cosynth.models.selector import FEATURES, VERSION, digest, features, fit_weights, load_selector
from scripts.pilot_hybrid_audio import snapshot

ROOT = Path(__file__).resolve().parents[1]

PILOT = ROOT / "outputs/local_pilot"
SYSTEMS = ("flow", "regression")
K = 4
PENALTY = 0.1


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dev_set(folder, val):
    settings = read(folder / "settings.json")
    ids = settings["ids"]
    if (
        settings["split"] != "s2a_val"
        or settings["n_candidates"] != K
        or len(ids) < 8
        or len(ids) != len(set(ids))
        or not set(ids) <= set(val.sample_ids)
    ):
        raise ValueError("Invalid validation sample IDs or layout")
    files = [folder / s / f"{sid}_{j}.wav" for s in SYSTEMS for sid in ids for j in range(K)]
    return val.select(ids), files


def original_set(root, ids):
    """Recover actual choices, not argmax of the rounded manifest scores."""
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Missing or duplicate test IDs")
    paths, chosen = [], []
    for system in SYSTEMS:
        directory = root / f"{system}_f" / "S2A/ttas/test"
        rows = read_jsonl(directory / "manifest.jsonl")
        by_id = {r["sample_id"]: r["model_extra"] for r in rows}
        if len(rows) != len(by_id) or set(by_id) != set(ids):
            raise ValueError(f"Unpaired manifest in {directory}")
        for sid in ids:
            row = by_id[sid]
            expected = [f"candidates/{sid}_{j}.wav" for j in range(K)]
            if (
                row["prior"] != system
                or row["candidate_files"] != expected
                or type(row["chosen"]) is not int
                or not 0 <= row["chosen"] < K
            ):
                raise ValueError(f"Invalid candidate group {system}/{sid}")
            paths.extend(directory / f for f in expected)
            chosen.append(row["chosen"])
    return paths, torch.tensor(chosen).reshape(len(SYSTEMS), len(ids))


def encode(model, paths, out, device, batch):
    from cosynth.embeddings.clap import ClapEmbedder
    from scripts.selector_clap import embed_batch

    # Cache keyed by encoder, ordered paths and source file metadata.
    stamp = hashlib.sha256(str(model).encode())
    for path in paths:
        stat = path.stat()
        stamp.update(f"\0{path.resolve()}\0{stat.st_size}:{stat.st_mtime_ns}".encode())
    if out.exists():
        cache = torch.load(out, map_location="cpu", weights_only=True)
        if cache["stamp"] != stamp.hexdigest() or len(cache["vectors"]) != len(paths):
            raise ValueError(f"Stale embeddings in {out}. Use a fresh --out.")
        return cache["vectors"]
    clap = ClapEmbedder(str(model), device)
    vectors = []
    start = time.monotonic()
    print(f"{out.stem}: encoding {len(paths)} files", flush=True)
    for i in range(0, len(paths), batch):
        waves = [load_mono(p, 16000) for p in paths[i : i + batch]]
        v = embed_batch(clap, waves).cpu()
        if i == 0:
            ref = clap.embed_audio(waves[:4], 16000).cpu()
            check = F.cosine_similarity(ref, v[: len(ref)]).min().item()
            print(f"Fast vs standard minimum cosine {check:.8f}", flush=True)
            if check < 0.9999:
                raise RuntimeError("Fast tokenization mismatch")
        if not torch.isfinite(v).all() or len(v) != len(waves):
            raise ValueError("Corrupt CLAP embeddings")
        vectors.append(v)
        if i % (batch * 50) == 0 or i + batch >= len(paths):
            print(
                out.stem,
                min(i + batch, len(paths)),
                "/",
                len(paths),
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    del clap
    gc.collect()
    torch.cuda.empty_cache()
    result = torch.cat(vectors)
    tmp = out.with_suffix(".tmp")
    torch.save({"stamp": stamp.hexdigest(), "vectors": result}, tmp)
    tmp.replace(out)
    return result


def group_cv(x, y):
    """Keep both sets of renders for a given utterance in the same fold."""
    n = x.shape[1]
    held = torch.empty_like(y)
    for fold in range(4):
        mask = torch.arange(n) % 4 == fold
        w = fit_weights(x[:, ~mask].flatten(0, 1), y[:, ~mask].flatten(0, 1), PENALTY)
        held[:, mask] = x[:, mask] @ w
    return held


def fit(cfg, args, cp, rp):
    val = PairEmbeddings.load(Path(cfg.paths.cache) / "embeddings/s2a_val.pt")
    data, files = dev_set(args.dev, val)
    n = len(data)
    audio = encode(cfg.paths.clap_audioldm, files, args.out / "dev.pt", args.device, args.batch)
    groups = audio.reshape(len(SYSTEMS), n, K, -1)
    compat, reg = load_compat(cp), load_prior(rp)
    x = torch.stack([features(data.speech, g, compat, reg) for g in groups])
    # Supervision is limited to the validation subset in the AudioLDM representation.
    y = (groups * F.normalize(data.ambience, dim=-1)[None, :, None, :]).sum(-1)
    cv = group_cv(x, y)
    weights = fit_weights(x.flatten(0, 1), y.flatten(0, 1), PENALTY)
    plan = {
        "version": VERSION,
        "features": list(FEATURES),
        "weights": weights.tolist(),
        "checkpoint_sha256": {"compat": digest(cp), "regression": digest(rp)},
        "split": "s2a_val",
        "development_ids": data.sample_ids,
        "penalty": PENALTY,
        "target": "AudioLDM CLAP cosine",
        "development_settings_sha256": digest(args.dev / "settings.json"),
    }
    dst = args.out / "selector.json"
    if dst.exists() and read(dst) != plan:
        raise ValueError("Existing selector differs. Use a fresh output location.")
    save(dst, plan)
    print("Frozen weights", dict(zip(FEATURES, weights.tolist())), flush=True)
    stats = {}
    for i, name in enumerate(SYSTEMS):
        stats[name] = compare_selections(y[i], x[i, :, :, 0].argmax(1), cv[i].argmax(1))
        print("Dev CV", name, stats[name], flush=True)
    save(args.out / "dev_cv.json", stats)


def pilot(cfg, args, cp, rp):
    """Replay the previous 10-utterance pilot, keeping the original renders and labels."""
    folder = PILOT / "hybrid_audio/matched50"
    ridge = PILOT / "ridge_audio"
    ids = read(folder / "settings.json")["ids"]
    frozen = args.out / "selector.json"
    if (
        ids != read(ridge / "settings.json")["ids"]
        or len(ids) != len(set(ids))
        or set(ids) & set(read(frozen)["development_ids"])
    ):
        raise ValueError("Incompatible or overlapping pilot inputs")
    val = PairEmbeddings.load(Path(cfg.paths.cache) / "embeddings/s2a_val.pt").select(ids)
    selector = load_selector(frozen, cp, rp)
    sources = {"flow": folder, "regression": folder, "hybrid_50_50": folder, "regression_ridge_50_50": ridge}
    files = [
        source / system / f"{sid}_{j}.wav"
        for system, source in sources.items()
        for sid in ids
        for j in range(K)
    ]
    audio = encode(cfg.paths.clap_audioldm, files, args.out / "pilot.pt", args.device, args.batch)
    groups = audio.reshape(len(sources), len(ids), K, -1)
    picks = [selector.score_candidates(val.speech, g).argmax(1) for g in groups]
    report = {"selector_sha256": digest(frozen), "split": "s2a_val", "development_overlap": 0, "systems": {}}
    for i, (system, source) in enumerate(sources.items()):
        original = read(source / "results.json")[system]
        scores = torch.tensor(original["all_cosines"])
        baseline = torch.tensor(original["chosen"])
        torch.testing.assert_close(
            scores[torch.arange(len(ids)), baseline], torch.tensor(original["per_sample"]["selected"])
        )
        result = compare_selections(scores, baseline, picks[i])
        report["systems"][system] = {**result, "chosen": picks[i].tolist()}
        print(
            system,
            result["baseline"],
            result["proposed"],
            result["baseline_best_rate"],
            result["proposed_best_rate"],
            flush=True,
        )
    save(args.out / "pilot_summary.json", report)


def metrics(reference, vectors, baseline, picks):
    sim = (vectors * reference[:, None]).sum(-1)
    info = compare_selections(sim, baseline, picks)
    # Check if generic sounds increase cosine without helping discriminate contexts.
    rows = torch.arange(len(reference))
    for key, idx in (("old", baseline), ("new", picks)):
        matrix = vectors[rows, idx] @ reference.T
        own = matrix.diagonal()
        wrong = (matrix.sum(1) - own) / (len(reference) - 1)
        info[key + "_margin"] = float((own - wrong).mean())
        info[key + "_recall_at_10"] = float(((matrix > own[:, None]).sum(1) < 10).float().mean())
    return info


def export_manifests(cfg, out):
    """Link the selected WAVs directly into new manifests for the offline evaluation tools."""
    from cosynth.eval.pipeline import load_systems

    sha = digest(out / "selector.json")
    report = read(out / "test_summary.json")
    if report["selector_sha256"] != sha:
        raise ValueError("Test results belong to another selector")
    dataset = Path(cfg.paths.ttas).resolve()
    source = read_jsonl(Path(cfg.paths.data) / "manifests/s2a/test.jsonl")
    labels = {r["sample_id"]: r for r in source}
    root = Path(cfg.paths.outputs) / "generations"
    ids = PairEmbeddings.load(Path(cfg.paths.cache) / "embeddings/s2a_test.pt").sample_ids
    paths, old = original_set(root, ids)
    target = out / "manifests/s2a"
    manifests = {}
    for i, system in enumerate(SYSTEMS):
        rows = read_jsonl(out / f"{system}_choices.jsonl")
        if [r["sample_id"] for r in rows] != ids or len(rows) != report["n_inputs"]:
            raise ValueError("Unexpected choice order")
        records = {system + "_f": [], system + "_selector": []}
        for j, (row, sid) in enumerate(zip(rows, ids, strict=True)):
            if (
                row["prior"] != system
                or int(old[i, j]) != row["old_chosen"]
                or len(row["scores"]) != K
                or row["chosen"] != row["scores"].index(max(row["scores"]))
            ):
                raise ValueError(f"Inconsistent choices for {system}/{sid}")
            entry = {k: str(dataset / labels[sid][k]) for k in ("audio_file", "speech_file")}
            for name, choice in ((system + "_f", "old_chosen"), (system + "_selector", "chosen")):
                wav = paths[(i * len(ids) + j) * K + row[choice]].absolute()
                if choice == "chosen" and wav != Path(row["output_file"]):
                    raise ValueError("Choice points to a different candidate file")
                records[name].append(
                    dict(
                        sample_id=sid,
                        task="S2A",
                        model=name,
                        source=entry,
                        output_file=str(wav),
                        study="selector-test-" + sha,
                    )
                )
        for name, entries in records.items():
            manifests[name] = target / f"{name}.jsonl"
            write_jsonl(entries, manifests[name])
    result = load_systems(manifests, direction="s2a", dataset_root=None)
    print("Verified", {k: len(v) for k, v in result.systems.items()})


def evaluator_checkpoint(path, cp, speech_dim):
    if digest(path) == digest(cp):
        raise ValueError("The evaluation checkpoint duplicates f_es")
    model = load_compat(path)
    if model.speech_norm.mean.numel() != speech_dim or model.ambience_norm.mean.numel() != 512:
        raise ValueError("Expected the Whisper and AudioLDM CLAP evaluation model")
    return model


def evaluate(cfg, args, cp, rp):
    path = args.out / "selector.json"
    selector = load_selector(path, cp, rp)
    test = PairEmbeddings.load(Path(cfg.paths.cache) / "embeddings/s2a_test.pt")
    ids = test.sample_ids
    if set(ids) & selector.development_ids:
        raise ValueError("Overlapping development/test IDs")
    independent = (
        evaluator_checkpoint(args.compat_eval, cp, test.speech.shape[1]) if args.compat_eval else None
    )
    files, old = original_set(Path(cfg.paths.outputs) / "generations", ids)
    audio = encode(cfg.paths.clap_audioldm, files, args.out / "test.pt", args.device, args.batch)
    groups = audio.reshape(len(SYSTEMS), len(ids), K, -1)
    choices, replayed, reproduction, score_agreement = [], [], {}, {}
    # Commit choices to local result files before any independent evaluation.
    for i, system in enumerate(SYSTEMS):
        scores = torch.cat(
            [
                selector.score_candidates(s, c)
                for s, c in zip(test.speech.split(128), groups[i].split(128), strict=True)
            ]
        )
        picks = scores.argmax(1)
        choices.append(picks)
        # Archived scores were computed on floating point renders before exporting
        # the 16-bit WAVs. Keep both comparisons instead of silently replacing picks.
        current = selector.compat.score(
            test.speech.repeat_interleave(K, dim=0), groups[i].flatten(0, 1)
        ).view(len(ids), K)
        again = current.argmax(1)
        replayed.append(again)
        source = Path(cfg.paths.outputs) / "generations" / f"{system}_f" / "S2A/ttas/test/manifest.jsonl"
        original = {r["sample_id"]: r["model_extra"]["scores"] for r in read_jsonl(source)}
        saved = torch.tensor([original[sid] for sid in ids])
        corr = torch.corrcoef(torch.stack((current.flatten(), saved.flatten())))[0, 1]
        if (
            not torch.isfinite(corr)
            or corr < 0.99
            or not torch.allclose(saved.max(1).values, saved.gather(1, old[i, :, None]).flatten())
        ):
            raise ValueError(f"Stored scores inconsistent with f_es or manifest for {system}")
        score_agreement[system] = {"pearson": float(corr), "mae": float((current - saved).abs().mean())}
        reproduction[system] = int((again == old[i]).sum())
        rows = []
        for j, sid in enumerate(ids):
            index = int(picks[j])
            rows.append(
                {
                    "sample_id": sid,
                    "prior": system,
                    "chosen": index,
                    "old_chosen": int(old[i, j]),
                    "replayed_chosen": int(again[j]),
                    "scores": scores[j].tolist(),
                    "output_file": str(files[(i * len(ids) + j) * K + index].resolve()),
                }
            )
        write_jsonl(rows, args.out / f"{system}_choices.jsonl")
        print(
            "Picks saved",
            system,
            "changed",
            int((old[i] != picks).sum()),
            "f_es reproduced",
            reproduction[system],
            flush=True,
        )
    other = str(snapshot(cfg.models.clap_laion, "config.json"))
    refs = [Path(cfg.paths.ttas) / "audio" / f"{sid}.wav" for sid in ids]
    laion = encode(other, refs + files, args.out / "laion.pt", args.device, args.batch)
    target = laion[: len(ids)]
    candidates = laion[len(ids) :].reshape(len(SYSTEMS), len(ids), K, -1)
    report = {
        "selector_sha256": digest(path),
        "split": "s2a_test",
        "n_inputs": len(ids),
        "development_overlap": 0,
        "f_es_reproduced": reproduction,
        "baseline": "stored_chosen",
        "f_es_score_agreement": score_agreement,
        "primary_metric": "CLAP LAION audio-to-reference cosine",
        "systems": {},
    }
    if independent is not None:
        report["compat_eval_sha256"] = digest(args.compat_eval)
    for i, system in enumerate(SYSTEMS):
        block = metrics(target, candidates[i], old[i], choices[i])
        block["vs_f_es_replayed_on_pcm"] = metrics(target, candidates[i], replayed[i], choices[i])
        if independent is not None:
            f = independent.score(test.speech.repeat_interleave(K, dim=0), groups[i].flatten(0, 1)).view(
                len(ids), K
            )
            block["heldout_compat"] = compare_selections(f, old[i], choices[i])
        report["systems"][system] = block
        print(system, block, flush=True)
    save(args.out / "test_summary.json", report)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "test", "both", "pilot", "export"))
    p.add_argument("--out", type=Path, default=PILOT / "selector")
    p.add_argument("--dev", type=Path, default=PILOT / "selector_dev")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--compat-eval", type=Path, help="Optional independent checkpoint for assessment only")
    args = p.parse_args()
    if args.batch < 1:
        p.error("--batch must be positive")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cfg = load_config("s2a")
    ckpts = Path(cfg.paths.outputs)
    cp = ckpts / "compat/f_es/model.pt"
    rp = ckpts / "priors/regression/model.pt"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("fit", "both"):
        fit(cfg, args, cp, rp)
    if args.stage == "pilot":
        pilot(cfg, args, cp, rp)
    if args.stage == "export":
        export_manifests(cfg, args.out)
    if args.stage in ("test", "both"):
        evaluate(cfg, args, cp, rp)


if __name__ == "__main__":
    main()
