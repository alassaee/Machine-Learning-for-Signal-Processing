import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cosynth.config import load_config


def list_entries(repo: str, commit: str, kind: str) -> list[dict]:
    url = f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"
    with urllib.request.urlopen(url) as response:
        tree = json.load(response)["tree"]
    return [entry for entry in tree if entry["path"].endswith(f"/{kind}.wav")]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", default="reference_audio")
    args = parser.parse_args()

    cfg = load_config()
    repo, commit = cfg.dataset.samples_repo, cfg.dataset.samples_commit
    destination = Path(cfg.paths.data) / "paper_samples" / args.kind
    destination.mkdir(parents=True, exist_ok=True)
    entries = list_entries(repo, commit, args.kind)

    def fetch(entry: dict) -> bool:
        target = destination / f"{Path(entry['path']).parent.name}.wav"
        if not target.exists() or target.stat().st_size != entry["size"]:
            url = f"https://raw.githubusercontent.com/{repo}/{commit}/{entry['path']}"
            urllib.request.urlretrieve(url, target)
        return target.stat().st_size == entry["size"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        complete = sum(pool.map(fetch, entries))
    print(f"{args.kind}: {complete}/{len(entries)} files complete in {destination}")
    return 0 if entries and complete == len(entries) else 1


if __name__ == "__main__":
    sys.exit(main())
