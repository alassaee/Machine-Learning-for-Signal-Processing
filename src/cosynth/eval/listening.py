import hashlib
import json
import random
import secrets
import threading
from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

from cosynth.data.manifests import read_jsonl, write_jsonl

PAGE = Path(__file__).with_name("listening.html")
ADMIN_PAGE = Path(__file__).with_name("listening_admin.html")


def select_tasks(
    ids: Iterable[str],
    directions: Iterable[str] = ("a2s", "s2a"),
    per_direction: int = 6,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Share a fixed subset between human and automated judges, avoiding repeated pairs where possible."""
    pool = sorted(set(ids))
    names = tuple(directions)
    if not pool or not names or per_direction < 1:
        raise ValueError("Aucun exemple disponible pour le test d’écoute.")
    random.Random(seed).shuffle(pool)
    count = min(per_direction, len(pool))
    return [
        (direction, pool[(i * count + j) % len(pool)])
        for i, direction in enumerate(names)
        for j in range(count)
    ]


def _token(key: bytes, *parts: str) -> str:
    """Opaque, stable across restarts, different for every participant."""
    return hashlib.blake2s("\0".join(parts).encode(), key=key, digest_size=16).hexdigest()


class ListeningTest:
    def __init__(
        self,
        directions: dict,
        items: list[dict],
        overall: dict,
        ratings: str | Path,
        *,
        per_direction: int = 6,
        seed: int = 42,
        ridge_choices: Path | None = None,
    ):
        self.directions = deepcopy(directions)
        self.items = items
        self.overall = overall
        self.ids = {item["id"] for item in items}
        self.ratings = Path(ratings)
        self.sessions = self.ratings.with_suffix(".sessions.jsonl")
        self.lock = threading.RLock()
        self._audio: dict[str, Path] = {}
        self.selected_files: dict[tuple[str, str, str], Path] = {}
        self.aliases: dict[tuple[str, str], dict[str, str]] = {}
        self.ridge = ridge_choices is not None

        self.tasks = select_tasks(self.ids, self.directions, per_direction, seed)
        if self.ridge:
            from cosynth.eval.listening_ridge import attach_ridge

            fingerprints = attach_ridge(self, ridge_choices)
        # A changed study must not silently reinterpret previously assigned tasks.
        design = [self.tasks, self.public_data(), {d: self.systems(d) for d in self.directions}]
        if self.ridge:
            design.append(fingerprints)
        self.study = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()

    def systems(self, direction: str) -> list[str]:
        return ["reference", *[system["id"] for system in self.directions[direction]["systems"]]]

    def sources(self, direction: str) -> dict[str, Path]:
        spec = self.directions[direction]
        folders = {"input": spec["input"]["path"], "reference": spec["reference"]["path"]}
        folders.update({system["id"]: system["path"] for system in spec["systems"]})
        return {source: Path(folder) for source, folder in folders.items()}

    def audio_file(self, direction: str, source: str, sample_id: str) -> Path | None:
        if direction not in self.directions or sample_id not in self.ids:
            return None
        selected = self.selected_files.get((direction, source, sample_id))
        if selected:
            return selected
        folder = self.sources(direction).get(source)
        return folder / f"{sample_id}.wav" if folder else None

    def missing_files(self, *, all_items: bool = True) -> list[Path]:
        tasks = [(d, i) for d in self.directions for i in sorted(self.ids)] if all_items else self.tasks
        missing = []
        for direction, sample_id in tasks:
            for source in self.sources(direction):
                path = self.audio_file(direction, source, sample_id)
                if not path.is_file():
                    missing.append(path)
        return missing

    def stimuli(self, direction: str, sample_id: str) -> list[str]:
        shared = self.aliases.get((direction, sample_id), {})
        return [s for s in self.systems(direction) if s not in shared]

    def public_data(self) -> dict:
        directions = {
            name: {"title": spec["title"], "input": spec["input"]["name"], "criteria": spec["criteria"]}
            for name, spec in self.directions.items()
        }
        data = {"directions": directions, "overall": self.overall, "total": len(self.tasks)}
        if self.ridge:
            data["excerpts"] = sum(len(self.stimuli(d, sid)) for d, sid in self.tasks)
        return data

    def admin_data(self) -> dict:
        data = self.public_data()
        for name, spec in self.directions.items():
            data["directions"][name].update(
                reference=spec["reference"]["name"],
                systems=[{"id": s["id"], "name": s["name"]} for s in spec["systems"]],
            )
        data["items"] = self.items
        data["study"] = self.study
        return data

    def _sessions(self) -> dict:
        if not self.sessions.exists():
            return {}
        return {entry["code"]: entry for entry in read_jsonl(self.sessions)}

    def start(self) -> dict:
        with self.lock:
            used = set(self._sessions()) | {r["rater"] for r in self.read()}
            codes = (f"{number:04d}" for number in range(10_000))
            free = [code for code in codes if code not in used]
            if not free:
                raise ValueError("Il ne reste aucun code disponible pour cette étude.")
            code = secrets.choice(free)
            session = {"code": code, "key": secrets.token_hex(16), "study": self.study}
            write_jsonl([session], self.sessions, append=True)
            return self.resume(code)

    def _schedule(self, code: str) -> tuple[bytes, dict[str, tuple[str, str]]]:
        if not isinstance(code, str) or len(code) != 4 or not code.isascii() or not code.isdecimal():
            raise ValueError("Saisis les quatre chiffres de ton code.")
        session = self._sessions().get(code)
        if session is None:
            raise ValueError("Code inconnu. Vérifie les quatre chiffres et réessaie.")
        if session["study"] != self.study:
            raise ValueError("Ce code appartient à une autre version du test.")
        key = bytes.fromhex(session["key"])
        # Sorting independent, uniformly distributed tokens shuffles the shared subset.
        order = {_token(key, "task", d, i): (d, i) for d, i in self.tasks}
        return key, dict(sorted(order.items()))

    def _stimuli(self, key: bytes, token: str, direction: str, sample_id: str) -> list[str]:
        return sorted(self.stimuli(direction, sample_id), key=lambda s: _token(key, "order", token, s))

    def _pending(self, code: str, order: dict) -> dict[str, set[str]]:
        """Only advance when every stimulus is saved, even after an interrupted append."""
        index = {task: token for token, task in order.items()}
        missing = {token: set(self.stimuli(d, sid)) for token, (d, sid) in order.items()}
        for row in self.read():
            if row["rater"] == code and row.get("study") == self.study:
                token = index.get((row["direction"], row["sample_id"]))
                if token:
                    missing[token].discard(row["system"])
        return {token: systems for token, systems in missing.items() if systems}

    def resume(self, code: str) -> dict:
        with self.lock:
            key, order = self._schedule(code)
            remaining = self._pending(code, order)
            task = None
            if remaining:
                token = next(iter(remaining))
                direction, sample_id = order[token]

                def url(source: str) -> str:
                    name = _token(key, "audio", token, source) + ".wav"
                    self._audio[name] = self.audio_file(direction, source, sample_id)
                    return f"/audio/{name}"

                task = {
                    "id": token,
                    "direction": direction,
                    "input": url("input"),
                    "clips": [url(source) for source in self._stimuli(key, token, direction, sample_id)],
                }
            return {"code": code, "done": len(order) - len(remaining), "total": len(order), "task": task}

    def anonymous_audio(self, name: str) -> Path | None:
        with self.lock:
            return self._audio.get(name)

    def submit(self, code: str, task: str, ratings: list[dict]) -> dict:
        with self.lock:
            key, order = self._schedule(code)
            if not isinstance(task, str) or task not in order:
                raise ValueError("Exemple inconnu. Reprends le test avec ton code.")
            remaining = self._pending(code, order)
            if task not in remaining:
                # Retried request after a lost response. Never replace or duplicate the original scores.
                return self.resume(code)
            if task != next(iter(remaining)):
                raise ValueError("Cet exemple ne correspond pas à ta progression.")
            direction, sample_id = order[task]
            systems = self._stimuli(key, task, direction, sample_id)
            if not isinstance(ratings, list) or len(ratings) != len(systems):
                raise ValueError("Note tous les extraits avant de continuer.")
            rows = []
            positions = set()
            for answer in ratings:
                if not isinstance(answer, dict) or set(answer) != {"position", "scores", "overall"}:
                    raise ValueError("Une réponse est incomplète ou mal formée.")
                pos = answer["position"]
                if type(pos) is not int or pos not in range(len(systems)) or pos in positions:
                    raise ValueError("Chaque extrait doit être noté une seule fois.")
                positions.add(pos)
                rows.append(
                    {
                        **answer,
                        "rater": code,
                        "direction": direction,
                        "sample_id": sample_id,
                        "system": systems[pos],
                    }
                )
            self.save([row for row in rows if row["system"] in remaining[task]])
            return self.resume(code)

    def validate(self, row: dict) -> dict:
        direction = row["direction"]
        criteria = {c["id"] for c in self.directions[direction]["criteria"]}
        rater = row["rater"].strip()
        scores = row["scores"]
        if not rater:
            raise ValueError("Renseigne un identifiant.")
        if row["sample_id"] not in self.ids or row["system"] not in self.stimuli(direction, row["sample_id"]):
            raise ValueError("Extrait inconnu.")
        if (
            not isinstance(scores, dict)
            or set(scores) != criteria
            or any(type(value) is not int or value not in range(1, 6) for value in scores.values())
        ):
            raise ValueError("Donne à chaque critère une note entière entre 1 et 5.")
        if type(row["overall"]) is not int or row["overall"] not in range(101):
            raise ValueError("Donne une note globale entière entre 0 et 100.")
        clean = {
            "rater": rater,
            "direction": direction,
            "sample_id": row["sample_id"],
            "system": row["system"],
            "position": int(row["position"]),
            "scores": scores,
            "overall": row["overall"],
        }
        shared = self.aliases.get((direction, row["sample_id"]), {})
        also = [s for s, main in shared.items() if main == row["system"]]
        if also:
            clean["shared_with"] = also
        return clean

    def save(self, rows: list[dict]) -> int:
        saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        clean = [{**self.validate(row), "saved_at": saved_at, "study": self.study} for row in rows]
        with self.lock:
            write_jsonl(clean, self.ratings, append=True)
        return len(clean)

    def read(self) -> list[dict]:
        with self.lock:
            return read_jsonl(self.ratings) if self.ratings.exists() else []


def load_listening_test(cfg, *, admin: bool = False) -> ListeningTest:
    spec = OmegaConf.to_container(cfg.listening, resolve=True)
    ids = sorted(path.stem for path in Path(spec["samples"], "reference_audio").glob("*.wav"))
    items = [{"id": sample_id} for sample_id in ids]
    if admin:
        rows = {
            r["sample_id"]: r for r in read_jsonl(Path(cfg.paths.data) / "manifests" / "a2s" / "test.jsonl")
        }
        ours = {r["sample_id"]: r["model_extra"] for r in read_jsonl(spec["our_a2s_manifest"])}
        for item in items:
            i = item["id"]
            item.update(
                caption=rows[i]["audio_cap"],
                transcript=rows[i]["speech_text"],
                ours_text=ours[i]["texts"][ours[i]["chosen"]],
            )
    choices = spec.get("ridge_choices")
    return ListeningTest(
        spec["directions"],
        items,
        spec["overall"],
        spec["ratings"],
        per_direction=spec.get("per_direction", 6),
        seed=spec.get("seed", 42),
        ridge_choices=Path(__file__).resolve().parents[3] / choices if choices else None,
    )
