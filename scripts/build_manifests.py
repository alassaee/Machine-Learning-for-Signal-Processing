import sys
import urllib.request
from pathlib import Path

from cosynth.config import load_config
from cosynth.data.manifests import (
    DIRECTIONS,
    EXPECTED_COUNTS,
    SPLITS,
    filter_split,
    read_jsonl,
    write_jsonl,
)

LEDGER_FILE = "data/quality/ttas_geval_audio_v6_eligibility_v2.jsonl"


def download(source: str, relative_path: str, destination: Path) -> Path:
    path = destination / Path(relative_path).name
    if not path.exists():
        destination.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{source}/{relative_path}", path)
    return path


def main() -> int:
    cfg = load_config()
    root = Path(cfg.paths.data) / "manifests"
    source = cfg.dataset.manifests_source
    ledger = read_jsonl(download(source, LEDGER_FILE, root / "source"))
    mismatches = 0
    for split in SPLITS:
        rows = read_jsonl(download(source, f"data/splits/ttas_{split}.jsonl", root / "source"))
        for direction in DIRECTIONS:
            kept = filter_split(rows, ledger, direction, split)
            write_jsonl(kept, root / direction / f"{split}.jsonl")
            expected = EXPECTED_COUNTS[direction][split]
            status = "ok" if len(kept) == expected else f"expected {expected}"
            mismatches += len(kept) != expected
            print(f"{direction} {split:<5} {len(kept):>6} {status}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
