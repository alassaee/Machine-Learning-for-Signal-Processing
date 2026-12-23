import argparse
import json
import sys
from pathlib import Path

import torch

from cosynth.config import load_config
from cosynth.data.audio import load_mono
from cosynth.data.pairs import PairEmbeddings
from cosynth.embeddings.clap import ClapEmbedder
from cosynth.eval.retrieval import recall_among_candidates

SAMPLE_RATE = 16000


def parse_systems(values: list[str]) -> dict[str, Path]:
    systems = {}
    for value in values:
        name, folder = value.split("=", 1)
        systems[name] = Path(folder)
    return systems


def embed_folder(clap: ClapEmbedder, folder: Path, sample_ids: list[str], batch: int = 16) -> torch.Tensor:
    vectors = []
    for start in range(0, len(sample_ids), batch):
        waves = [
            load_mono(folder / f"{sample_id}.wav", SAMPLE_RATE)
            for sample_id in sample_ids[start : start + batch]
        ]
        vectors.append(clap.embed_audio(waves, SAMPLE_RATE))
    return torch.cat(vectors)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--reference-dir", default=None)
    parser.add_argument("--system", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_config()
    device = cfg.device if torch.cuda.is_available() else "cpu"
    sample_ids = PairEmbeddings.load(args.embeddings).sample_ids
    reference_dir = Path(args.reference_dir or Path(cfg.paths.ttas) / "audio")
    systems = parse_systems(args.system)
    scores = {name: {sample_id: {} for sample_id in sample_ids} for name in systems}
    summary = {name: {} for name in systems}

    for judge, model_id in (
        ("audioldm_clap", cfg.paths.clap_audioldm),
        ("laion_clap", cfg.models.clap_laion),
    ):
        clap = ClapEmbedder(model_id, device)
        references = embed_folder(clap, reference_dir, sample_ids)
        for name, folder in systems.items():
            generated = embed_folder(clap, folder, sample_ids)
            similarity = generated @ references.T
            own = similarity.diagonal()
            rank = (similarity > own[:, None]).sum(dim=1) + 1
            for sample_id, value in zip(sample_ids, own.tolist()):
                scores[name][sample_id][judge] = round(value, 4)
            summary[name][judge] = {
                "similarity": round(own.mean().item(), 4),
                "R@1": round((rank <= 1).float().mean().item(), 4),
                "R@10": round((rank <= 10).float().mean().item(), 4),
                "R@1/100": round(recall_among_candidates(generated, references, k=1), 4),
                "R@10/100": round(recall_among_candidates(generated, references, k=10), 4),
            }
        del clap
        torch.cuda.empty_cache()

    print(f"{'system':<22} {'AudioLDM CLAP':>52}   {'LAION CLAP':>52}")
    for name, judges in summary.items():
        cells = [
            f"{j['similarity']:.3f}  R@1 {j['R@1']:.3f}  R@10 {j['R@10']:.3f}  R@10/100 {j['R@10/100']:.3f}"
            for j in judges.values()
        ]
        print(f"{name:<22} {cells[0]:>52}   {cells[1]:>52}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"summary": summary, "scores": scores}, indent=2), encoding="utf-8")
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
