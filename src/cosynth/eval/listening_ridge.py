"""Resolve frozen Ridge candidates without changing the original generated WAVs."""

import hashlib
import math
from pathlib import Path

from cosynth.data.manifests import read_jsonl

RIDGE_SYSTEMS = (("regression", "ours", "Régression"), ("flow", "flow", "Flow"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attach_ridge(test, choices: Path) -> list:
    """Add both S2A alternatives and group exact matches for each listening task."""
    spec = test.directions["s2a"]
    originals = {s["id"]: s for s in spec["systems"]}
    samples = {sid for d, sid in test.tasks if d == "s2a"}
    for prior, initial, label in RIDGE_SYSTEMS:
        rows = read_jsonl(choices / f"{prior}_choices.jsonl")
        by_id = {row["sample_id"]: row for row in rows}
        if len(rows) != len(by_id) or not test.ids.issubset(by_id):
            raise ValueError(f"Sélections {prior} absentes ou en double.")
        candidates = Path(originals[initial]["path"]).parent / "candidates"
        selected = f"{prior}_selector"
        originals[initial]["name"] = f"{label} · sélection initiale"
        spec["systems"].append({"id": selected, "name": f"{label} · Ridge", "path": str(candidates)})
        for sid in sorted(test.ids):
            row = by_id[sid]
            old, new, scores = row["old_chosen"], row["chosen"], row["scores"]
            path = candidates / f"{sid}_{new}.wav"
            if (
                row["prior"] != prior
                or len(scores) != 4
                or not all(type(i) is int and 0 <= i < 4 for i in (old, new))
                or not all(math.isfinite(x) for x in scores)
                or scores[new] != max(scores)
                or Path(row["output_file"]).name != path.name
            ):
                raise ValueError(f"Choix Ridge incohérent pour {prior} et {sid}.")
            test.selected_files["s2a", selected, sid] = path
            if sid in samples:
                original = test.audio_file("s2a", initial, sid)
                if digest(original) != digest(candidates / f"{sid}_{old}.wav"):
                    raise ValueError(f"Le choix initial de {prior} a changé pour {sid}.")

    # Only the frozen study subset affects the study ID, even in the 100-scene admin view.
    # Store the actual WAV hashes so a replaced file cannot silently change a resumed task.
    fingerprints = []
    for direction, sid in test.tasks:
        hashes = {s: digest(test.audio_file(direction, s, sid)) for s in test.sources(direction)}
        fingerprints.append([direction, sid, hashes])
        if direction == "s2a":
            seen = {}
            for source in test.systems(direction):
                canonical = seen.setdefault(hashes[source], source)
                if canonical != source:
                    test.aliases.setdefault((direction, sid), {})[source] = canonical
    return fingerprints
