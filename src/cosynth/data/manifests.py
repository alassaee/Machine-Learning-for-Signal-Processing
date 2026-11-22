import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

DIRECTIONS = ("a2s", "s2a")
SPLITS = ("train", "val", "test")
EXPECTED_COUNTS = {
    "a2s": {"train": 17596, "val": 2206, "test": 2197},
    "s2a": {"train": 15033, "val": 1887, "test": 1878},
}


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(rows: Iterable[dict], path: str | Path, append: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def compat_half(sample_id: str) -> str:
    return "f" if int(hashlib.md5(sample_id.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "f_eval"


def filter_split(rows: list[dict], ledger: list[dict], direction: str, split: str) -> list[dict]:
    kept = {
        (entry["audio_file"], entry["speech_file"])
        for entry in ledger
        if entry["split"] == split and entry[direction]["keep"]
    }
    return [
        {"sample_id": Path(row["audio_file"]).stem, **row}
        for row in rows
        if (row["audio_file"], row["speech_file"]) in kept
    ]
