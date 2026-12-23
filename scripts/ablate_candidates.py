import argparse
import json
import sys
from pathlib import Path

import torch

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.manifests import read_jsonl
from cosynth.data.pairs import PairEmbeddings
from cosynth.embeddings.clap import ClapEmbedder
from cosynth.eval.retrieval import recall_among_candidates

SAMPLE_RATE = 16000
JUDGES = ("audioldm_clap", "laion_clap")


def metrics(queries: torch.Tensor, references: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    similarity = queries @ references.T
    own = similarity.diagonal()
    rank = (similarity > own[:, None]).sum(dim=1) + 1
    return own, {
        "similarity": own.mean().item(),
        "R@1": (rank <= 1).float().mean().item(),
        "R@10": (rank <= 10).float().mean().item(),
        "R@1/100": recall_among_candidates(queries, references, k=1),
        "R@10/100": recall_among_candidates(queries, references, k=10),
    }


def embed_audio(
    claps: dict[str, ClapEmbedder], paths: list[Path], batch: int = 16
) -> dict[str, torch.Tensor]:
    vectors = {judge: [] for judge in claps}
    for start in range(0, len(paths), batch):
        waves = [load_mono(path, SAMPLE_RATE) for path in paths[start : start + batch]]
        for judge, clap in claps.items():
            vectors[judge].append(clap.embed_audio(waves, SAMPLE_RATE).cpu())
    return {judge: torch.cat(parts) for judge, parts in vectors.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["s2a", "a2s"], required=True)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--reference-dir", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_config()
    device = cfg.device if torch.cuda.is_available() else "cpu"
    sample_ids = PairEmbeddings.load(args.embeddings).sample_ids
    generation = Path(args.generation)
    records = {row["sample_id"]: row["model_extra"] for row in read_jsonl(generation / "manifest.jsonl")}
    missing = [sample_id for sample_id in sample_ids if sample_id not in records]
    if missing:
        print(f"{len(missing)} sample ids are missing from the manifest, for example {missing[:3]}")
        return 1
    extras = [records[sample_id] for sample_id in sample_ids]
    f_scores = torch.tensor([extra["scores"] for extra in extras])
    count, n = f_scores.shape
    rows = torch.arange(count)
    picks = {"first": torch.zeros(count, dtype=torch.long)}
    picks.update({f"f@{k}": f_scores[:, :k].argmax(dim=1) for k in range(2, n + 1)})
    stored = torch.tensor([extra["chosen"] for extra in extras])
    print(
        f"f@{n} from the rounded scores matches the stored choice for {(picks[f'f@{n}'] == stored).sum().item()} of {count}"
    )
    picks[f"f@{n}"] = stored

    reference_dir = Path(args.reference_dir or Path(cfg.paths.ttas) / "audio")
    claps = {
        judge: ClapEmbedder(model_id, device)
        for judge, model_id in zip(JUDGES, (cfg.paths.clap_audioldm, cfg.models.clap_laion))
    }
    references = embed_audio(claps, [reference_dir / f"{sample_id}.wav" for sample_id in sample_ids])
    if args.task == "s2a":
        candidates = embed_audio(
            claps, [generation / path for extra in extras for path in extra["candidate_files"]]
        )
    else:
        texts = [text for extra in extras for text in extra["transcripts"]]
        candidates = {
            judge: torch.cat([clap.embed_text(texts[i : i + 64]).cpu() for i in range(0, len(texts), 64)])
            for judge, clap in claps.items()
        }

    names = [*picks, f"random@{n}", f"judge_best@{n}"]
    summary = {name: {} for name in names}
    scores = {name: {sample_id: {} for sample_id in sample_ids} for name in names}
    agreement = {}
    for judge in JUDGES:
        grouped = candidates[judge].view(count, n, -1)
        reference = references[judge]
        own_all = (grouped * reference[:, None]).sum(dim=-1)
        best = own_all.argmax(dim=1)
        agreement[judge] = round((picks[f"f@{n}"] == best).float().mean().item(), 4)
        for name, index in {**picks, f"judge_best@{n}": best}.items():
            own, summary[name][judge] = metrics(grouped[rows, index], reference)
            for sample_id, value in zip(sample_ids, own.tolist()):
                scores[name][sample_id][judge] = round(value, 4)
        fixed = [metrics(grouped[:, k], reference)[1] for k in range(n)]
        summary[f"random@{n}"][judge] = {key: sum(m[key] for m in fixed) / n for key in fixed[0]}
        for sample_id, value in zip(sample_ids, own_all.mean(dim=1).tolist()):
            scores[f"random@{n}"][sample_id][judge] = round(value, 4)
    summary = {
        name: {j: {key: round(v, 4) for key, v in values.items()} for j, values in judges.items()}
        for name, judges in summary.items()
    }

    print(f"{'system':<16} {'AudioLDM CLAP':>40}   {'LAION CLAP':>40}")
    for name, judges in summary.items():
        cells = [
            f"{j['similarity']:.3f}  R@1/100 {j['R@1/100']:.3f}  R@10/100 {j['R@10/100']:.3f}"
            for j in judges.values()
        ]
        print(f"{name:<16} {cells[0]:>40}   {cells[1]:>40}")
    print(f"f@{n} picks the judge's best candidate: {agreement}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {"summary": summary, "f_picks_judge_best": agreement, "scores": scores},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
