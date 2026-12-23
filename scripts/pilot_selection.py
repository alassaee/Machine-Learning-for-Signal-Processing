"""Compare three selectors on the existing matched50 validation WAVs, offline on CPU."""

import ctypes
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "outputs/local_pilot"
RUN = PILOT / "hybrid_audio/matched50"
VARIANTS = ("regression", "flow", "hybrid_50_50")


def check_memory():
    if sys.platform == "win32":
        # MEMORYSTATUSEX has two DWORDs and seven 64-bit fields.
        status = (ctypes.c_uint64 * 8)()
        status[0] = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        free = status[2]
    else:
        free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    print(f"Available RAM: {free / 2**30:.2f} GiB", flush=True)
    if free < 4.5 * 2**30:
        raise SystemExit("Insufficient RAM for this pilot")


def select(f, similarity):
    # Rank 0 is best. Break ties in the mean ranks in favour of f_es.
    def ranks(x):
        return x.argsort(dim=1, descending=True, stable=True).argsort(dim=1)

    rf, rs = ranks(f), ranks(similarity)
    return {
        "f_es": f.argmax(1),
        "mlp_cos": similarity.argmax(1),
        "mean_rank": ((rf + rs) * rf.shape[1] + rf).argmin(1),
    }


def main():
    check_memory()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    from cosynth.config import load_config
    from cosynth.data.audio import load_mono
    from cosynth.data.manifests import read_jsonl
    from cosynth.data.pairs import PairEmbeddings
    from cosynth.embeddings.clap import ClapEmbedder
    from cosynth.models.prior import load_prior

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dest = RUN / "selection.json"
    if dest.exists():
        raise FileExistsError(dest)
    settings = json.loads((RUN / "settings.json").read_text(encoding="utf-8"))
    results = json.loads((RUN / "results.json").read_text(encoding="utf-8"))
    ids, k = settings["ids"], settings["n_candidates"]
    if (settings["split"], settings["selector"], k, len(ids), len(set(ids))) != (
        "s2a_val",
        "f_es",
        4,
        10,
        10,
    ):
        raise ValueError("Expected the matched validation run")
    cfg = load_config("s2a")
    val = PairEmbeddings.load(Path(cfg.paths.cache) / "embeddings/s2a_val.pt")
    idx = torch.randperm(len(val), generator=torch.Generator().manual_seed(settings["seed"]))[: len(ids)]
    if [val.sample_ids[i] for i in idx] != ids:
        raise ValueError("Wrong validation order")
    speech = val.speech[idx]
    del val
    paths = {}
    for name in VARIANTS:
        folder = RUN / name
        paths[name] = [folder / f"{sid}_{j}.wav" for sid in ids for j in range(k)]
        manifest = read_jsonl(PILOT / f"hybrid_manifests/s2a/{name}.jsonl")
        if set(paths[name]) != set(folder.glob("*.wav")):
            raise ValueError(f"Wrong set of WAVs in {folder}")
        for i, (row, chosen) in enumerate(zip(manifest, results[name]["chosen"], strict=True)):
            if row["sample_id"] != ids[i] or Path(row["output_file"]) != paths[name][k * i + chosen]:
                raise ValueError(f"Manifest alignment mismatch for {name} at {ids[i]}")
    check_memory()
    report = dict(
        ids=ids,
        split="s2a_val",
        n_candidates=k,
        ranks_tiebreak="f_es then candidate index",
        selection_space="CLAP AudioLDM",
        evaluation_space="CLAP LAION",
        systems={},
    )
    rate = settings["sample_rate"]
    with torch.inference_mode():
        prior = load_prior(Path(cfg.paths.outputs) / "priors/regression/model.pt", "cpu")
        prediction = prior.sample(speech)
        del prior
        clap = ClapEmbedder(cfg.paths.clap_audioldm, "cpu")
        for name, files in paths.items():
            batches = []
            for i in range(0, len(files), 2):
                waves = [load_mono(p, rate) for p in files[i : i + 2]]
                batches.append(clap.embed_audio(waves, rate))
            embeddings = torch.cat(batches).reshape(len(ids), k, -1)
            similarity = torch.cosine_similarity(embeddings, prediction, dim=-1)
            data = results[name]
            f = torch.tensor(data["f"])
            if f.shape != similarity.shape or not torch.isfinite(f + similarity).all():
                raise ValueError("Invalid selector input")
            choices = select(f, similarity)
            if choices["f_es"].tolist() != data["chosen"]:
                raise ValueError("Saved f_es choices do not agree with scores")
            # Only after deciding on all choices, consult the reference-based LAION scores.
            scores = torch.tensor(data["all_cosines"])
            if scores.shape != similarity.shape:
                raise ValueError("Unexpected candidate score layout")
            values = {method: scores[torch.arange(len(ids)), choice] for method, choice in choices.items()}
            base = values["f_es"]
            torch.testing.assert_close(base, torch.tensor(data["per_sample"]["selected"]))
            torch.testing.assert_close(scores[:, 0], torch.tensor(data["per_sample"]["first"]))
            torch.testing.assert_close(scores.mean(1), torch.tensor(data["per_sample"]["average"]))
            torch.testing.assert_close(scores.max(1).values, torch.tensor(data["per_sample"]["best"]))
            methods = {}
            for method, x in values.items():
                methods[method] = dict(
                    chosen=choices[method].tolist(),
                    selected=x.tolist(),
                    mean=x.mean().item(),
                    delta_vs_f_es=(x - base).mean().item(),
                    wins=(x > base).sum().item(),
                    losses=(x < base).sum().item(),
                )
                print(
                    name,
                    method,
                    round(x.mean().item(), 5),
                    methods[method]["wins"],
                    methods[method]["losses"],
                    flush=True,
                )
            report["systems"][name] = dict(mlp_cos=similarity.tolist(), selectors=methods)
    with dest.open("x", encoding="utf-8") as fp:
        fp.write(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
