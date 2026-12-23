import sys
from pathlib import Path

from cosynth.config import load_config
from cosynth.data.manifests import DIRECTIONS, SPLITS, compat_half, read_jsonl, write_jsonl
from cosynth.data.pairs import PairEmbeddings


def main() -> int:
    cfg = load_config()
    cache = Path(cfg.paths.cache) / "embeddings"
    manifests = Path(cfg.paths.data) / "manifests"
    for split in SPLITS:
        source = cache / f"all_{split}.pt"
        if not source.exists():
            print(f"{source.name} missing, skipped")
            continue
        pairs = PairEmbeddings.load(source)
        transcripts = {r["sample_id"]: r for r in read_jsonl(cache / f"all_{split}_transcripts.jsonl")}
        subsets = {
            f"{direction}_{split}": [
                row["sample_id"] for row in read_jsonl(manifests / direction / f"{split}.jsonl")
            ]
            for direction in DIRECTIONS
        }
        if split == "train":
            for half in ("f", "f_eval"):
                subsets[f"all_train_{half}"] = [s for s in pairs.sample_ids if compat_half(s) == half]
        for name, sample_ids in subsets.items():
            pairs.select(sample_ids).save(cache / f"{name}.pt")
            write_jsonl([transcripts[s] for s in sample_ids], cache / f"{name}_transcripts.jsonl")
            print(f"{name:<18} {len(sample_ids):>6} pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
