import threading
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

from cosynth.data.manifests import read_jsonl, write_jsonl

PAGE = Path(__file__).with_name("listening.html")


class ListeningTest:
    def __init__(self, directions: dict, items: list[dict], overall: dict, ratings: str | Path):
        self.directions = directions
        self.items = items
        self.overall = overall
        self.ids = {item["id"] for item in items}
        self.ratings = Path(ratings)
        self.lock = threading.Lock()

    def sources(self, direction: str) -> dict[str, Path]:
        spec = self.directions[direction]
        folders = {"input": spec["input"]["path"], "reference": spec["reference"]["path"]}
        folders.update({system["id"]: system["path"] for system in spec["systems"]})
        return {source: Path(folder) for source, folder in folders.items()}

    def audio_file(self, direction: str, source: str, sample_id: str) -> Path | None:
        if direction not in self.directions or sample_id not in self.ids:
            return None
        folder = self.sources(direction).get(source)
        return folder / f"{sample_id}.wav" if folder else None

    def missing_files(self) -> list[Path]:
        return [
            folder / f"{sample_id}.wav"
            for direction in self.directions
            for folder in self.sources(direction).values()
            for sample_id in sorted(self.ids)
            if not (folder / f"{sample_id}.wav").exists()
        ]

    def public_data(self) -> dict:
        directions = {
            name: {
                "title": spec["title"],
                "input": spec["input"]["name"],
                "reference": spec["reference"]["name"],
                "systems": [{"id": system["id"], "name": system["name"]} for system in spec["systems"]],
                "criteria": spec["criteria"],
            }
            for name, spec in self.directions.items()
        }
        return {"directions": directions, "overall": self.overall, "items": self.items}

    def validate(self, row: dict) -> dict:
        spec = self.directions[row["direction"]]
        rater = str(row["rater"]).strip()
        systems = ["reference"] + [system["id"] for system in spec["systems"]]
        criteria = [criterion["id"] for criterion in spec["criteria"]]
        scores = row["scores"]
        if not rater:
            raise ValueError("rater name is empty")
        if row["sample_id"] not in self.ids:
            raise ValueError(f"unknown sample {row['sample_id']}")
        if row["system"] not in systems:
            raise ValueError(f"unknown system {row['system']}")
        if sorted(scores) != sorted(criteria) or any(scores[c] not in range(1, 6) for c in criteria):
            raise ValueError("each criterion needs a score from 1 to 5")
        if row["overall"] not in range(0, 101):
            raise ValueError("overall must be between 0 and 100")
        return {
            "rater": rater,
            "direction": row["direction"],
            "sample_id": row["sample_id"],
            "system": row["system"],
            "position": int(row["position"]),
            "scores": {c: int(scores[c]) for c in criteria},
            "overall": int(row["overall"]),
        }

    def save(self, rows: list[dict]) -> int:
        saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        clean = [{**self.validate(row), "saved_at": saved_at} for row in rows]
        with self.lock:
            write_jsonl(clean, self.ratings, append=True)
        return len(clean)

    def read(self) -> list[dict]:
        with self.lock:
            return read_jsonl(self.ratings) if self.ratings.exists() else []


def load_listening_test(cfg) -> ListeningTest:
    spec = OmegaConf.to_container(cfg.listening, resolve=True)
    ids = sorted(path.stem for path in Path(spec["samples"], "reference_audio").glob("*.wav"))
    rows = {r["sample_id"]: r for r in read_jsonl(Path(cfg.paths.data) / "manifests" / "a2s" / "test.jsonl")}
    ours = {r["sample_id"]: r["model_extra"] for r in read_jsonl(spec["our_a2s_manifest"])}
    items = [
        {
            "id": sample_id,
            "caption": rows[sample_id]["audio_cap"],
            "transcript": rows[sample_id]["speech_text"],
            "ours_text": ours[sample_id]["texts"][ours[sample_id]["chosen"]],
        }
        for sample_id in ids
    ]
    return ListeningTest(spec["directions"], items, spec["overall"], spec["ratings"])
