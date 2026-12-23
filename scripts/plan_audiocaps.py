"""Create an offline, pre-scoring candidate list for a new TTAS-free corpus.

Read official AudioCaps v1 val.csv and test.csv. Retain metadata only, one
record per source video. No audio is fetched and no model selects examples.
The first 30 entries are a feasibility subset, counted within the 300.
"""

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.data.manifests import read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]

SEED = 7030
INPUTS = {
    "val": "dab1c96641d5f3053ddb99dca3949450da9a75737bda53e11cc0aa8b102be0c3",
    "test": "b91c4b7ded2f4f6e7db5b9c4983dc1e1dca3d556f505b61e3fd65cac7e1c638a",
}


def candidates(rows, blocked, split):
    index = {}
    for row in rows:
        key = row["youtube_id"]
        start = int(row["start_time"])
        if not re.fullmatch(r"[-_A-Za-z0-9]{11}", key) or start < 0:
            raise ValueError("Invalid AudioCaps source")
        if key in blocked:
            continue
        group = index.setdefault(
            key, {"youtube_id": key, "start_seconds": start, "split": split, "caption_ids": []}
        )
        ref = int(row["audiocap_id"])
        if group["start_seconds"] != start or ref in group["caption_ids"]:
            raise ValueError("Duplicate caption or different offset on the same video")
        group["caption_ids"].append(ref)
    return index


def sample(val, test, *, seed=SEED):
    if val.keys() & test.keys() or len(val) < 100 or len(test) < 200:
        raise ValueError("Need disjoint sources and at least 100 validation and 200 test videos")
    rng = random.Random(seed)
    a = rng.sample(sorted(val), 100)
    b = rng.sample(sorted(test), 200)
    rows = []
    for i in range(100):
        for record in (val[a[i]], test[b[2 * i]], test[b[2 * i + 1]]):
            rows.append({"slot": len(rows) + 1, "pilot": i < 10, **record})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT / "outputs/local_pilot/corpus/audiocaps")
    args = p.parse_args()
    root = Path(load_config().paths.data) / "manifests/source"
    splits = {
        split: {Path(r["audio_file"]).stem for r in read_jsonl(root / f"ttas_{split}.jsonl")}
        for split in ("train", "val", "test")
    }
    blocked = set.union(*splits.values())
    pools = {}
    summary = {
        "seed": SEED,
        "ttas_unique_sources": len(blocked),
        "source_sha256": INPUTS,
        "stage": "metadata_only",
        "audio_verified": False,
    }
    for split, expected in INPUTS.items():
        file = args.folder / f"{split}.csv"
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected the original AudioCaps v1 {split}.csv snapshot")
        with file.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        source = {r["youtube_id"] for r in rows}
        pools[split] = candidates(rows, blocked, split)
        summary[split] = {
            "videos": len(source),
            "eligible": len(pools[split]),
            "overlap": {k: len(source & v) for k, v in splits.items()},
        }
    rows = sample(**pools)
    summary.update(selected=len(rows), pilot=sum(r["pilot"] for r in rows))
    target = args.folder / "candidates.jsonl"
    if target.exists() and read_jsonl(target) != rows:
        raise ValueError("Existing shortlist differs")
    write_jsonl(rows, target)
    (args.folder / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
