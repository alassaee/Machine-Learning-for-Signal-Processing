"""Plan two-way plausibility duels exclusively between stored cosynth outputs."""

import hashlib
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from cosynth.config import load_config
from cosynth.data.manifests import EXPECTED_COUNTS, read_jsonl
from cosynth.eval.io.manifest import EvalItem
from scripts.pilot_local_duels import requests_for
from scripts.replicate_duels import PILOT, check_swap, reverse_labels

SEED = 7031
CONTRASTS = {
    "s2a": ("regression_flow_initial", "regression_flow_selector", "regression_flow_first"),
    "a2s": ("two_batch_winners", "two_batch_first", "best8_vs_lowest8"),
}


def allocate_own(ids, direction, public, already_pilot, seed):
    """Balance contrasts and letter mappings before reading any judge outcomes."""
    if len(ids) != len(set(ids)) or not set(public) <= set(ids):
        raise ValueError("Duplicate scenes or missing public subset")
    rng = random.Random(seed)
    eligible = sorted(set(ids) - set(public) - set(already_pilot))
    pilot = rng.sample(eligible, 12)
    rest = sorted(set(ids) - set(public) - set(pilot))
    prior = sorted(public)
    rng.shuffle(rest)
    rng.shuffle(prior)
    arms = [(c, m) for m in ("ab", "ba") for c in CONTRASTS[direction]]
    rng.shuffle(arms)
    result = []
    for i, key in enumerate(pilot + rest + prior):
        contrast, labels = arms[i % len(arms)]
        result.append(
            dict(
                sample_id=key,
                direction=direction,
                contrast=contrast,
                labels=labels,
                public=key in public,
                pilot=i < len(pilot),
            )
        )
    return result


def voice_pair(row, contrast):
    scores, winner = row["scores"], row["chosen"]
    if len(scores) != 8 or not 0 <= winner < 8 or scores[winner] != max(scores):
        raise ValueError("Invalid archived eight-way selection")
    if contrast == "two_batch_first":
        return 0, 4
    if contrast == "two_batch_winners":
        # Keep the archived N8 winner even when the stored scores are rounded.
        return tuple(
            winner if winner in group else max(group, key=scores.__getitem__)
            for group in (range(4), range(4, 8))
        )
    if contrast == "best8_vs_lowest8":
        return winner, min((i for i in range(8) if i != winner), key=scores.__getitem__)
    raise ValueError("Unknown speech contrast")


def index_manifest(path, ids):
    rows = read_jsonl(path)
    index = {r["sample_id"]: r for r in rows}
    if len(rows) != len(index) or set(index) != set(ids):
        raise ValueError(f"Unpaired or duplicate rows in {path}")
    return index


def candidate(folder, key, entry, i, n):
    expected = [f"candidates/{key}_{k}.wav" for k in range(n)]
    if (
        entry["candidate_files"] != expected
        or len(entry["scores"]) != n
        or type(i) is not int
        or not 0 <= i < n
    ):
        raise ValueError(f"Invalid candidate for {key}")
    return folder / expected[i]


def assemble():
    cfg = load_config("listening")
    root = Path(cfg.paths.outputs) / "generations"
    dataset = Path(cfg.paths.ttas)
    public = {p.stem for p in Path(cfg.listening.samples, "reference_audio").glob("*.wav")}
    if len(public) != 100:
        raise ValueError("Expected the 100 public IDs")
    entries, pilot = [], set()
    for n, d in enumerate(CONTRASTS):
        source = read_jsonl(Path(cfg.paths.data) / "manifests" / d / "test.jsonl")
        ids = [r["sample_id"] for r in source]
        if len(ids) != EXPECTED_COUNTS[d]["test"]:
            raise ValueError(f"Unexpected {d} test size")
        planned = allocate_own(ids, d, public, pilot, SEED + n)
        pilot.update(r["sample_id"] for r in planned if r["pilot"])
        if d == "a2s":
            folder = root / "retrieval_writer_f_n8/A2S/ttas/test"
            voices = index_manifest(folder / "manifest.jsonl", ids)
        else:
            sources = {}
            for system in ("regression", "flow"):
                directory = root / f"{system}_f" / "S2A/ttas/test"
                native = index_manifest(directory / "manifest.jsonl", ids)
                decisions = index_manifest(PILOT / "selector" / f"{system}_choices.jsonl", ids)
                sources[system] = directory, native, decisions
        for entry in planned:
            key, contrast = entry["sample_id"], entry["contrast"]
            if Path(key).name != key:
                raise ValueError("Invalid TTAS ID")
            if d == "a2s":
                meta = voices[key]["model_extra"]
                indices = voice_pair(meta, contrast)
                paths = [candidate(folder, key, meta, i, 8) for i in indices]
            else:
                paths = []
                for system, (directory, native, decisions) in sources.items():
                    meta, choice = native[key]["model_extra"], decisions[key]
                    if (
                        meta["prior"] != system
                        or choice["prior"] != system
                        or choice["old_chosen"] != meta["chosen"]
                        or len(choice["scores"]) != 4
                        or choice["chosen"] != choice["scores"].index(max(choice["scores"]))
                        or Path(choice["output_file"]) != candidate(directory, key, meta, choice["chosen"], 4)
                    ):
                        raise ValueError("Incorrect S2A selection")
                    i = {
                        "regression_flow_initial": meta["chosen"],
                        "regression_flow_selector": choice["chosen"],
                        "regression_flow_first": 0,
                    }[contrast]
                    paths.append(candidate(directory, key, meta, i, 4))
            context = dataset / ("audio" if d == "a2s" else "speech") / f"{key}.wav"
            entry.update(context=str(context), left=str(paths[0]), right=str(paths[1]))
            entries.append(entry)
    return entries


def fingerprint(path):
    with Path(path).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr < 1 or len(data) == 0:
        raise ValueError(f"Empty WAV {path}")
    mono = data.mean(axis=1)
    return digest, (sr, hashlib.sha256(mono.tobytes()).hexdigest()), len(mono) / sr


def verify_audio(entries, *, durations=None):
    """Check decoded signals, including files with different container headers."""
    paths = sorted({r[k] for r in entries for k in ("context", "left", "right")})
    with ThreadPoolExecutor(4) as workers:
        hashes = dict(zip(paths, workers.map(fingerprint, paths), strict=True))
    for item in entries:
        if hashes[item["left"]][1] == hashes[item["right"]][1]:
            raise ValueError(f"Identical outputs in {item['direction']} {item['sample_id']}")
    if durations is not None:
        durations.update({k: v[2] for k, v in hashes.items()})
    return {k: v[0] for k, v in hashes.items()}


def build_batch(entries, *, control):
    """Use the exact previous two-output prompt, with two generated files."""
    grouped, lookup = defaultdict(lambda: defaultdict(list)), {}
    for r in entries:
        if control and not r["pilot"]:
            continue
        d, name, k = r["direction"], r["contrast"], r["sample_id"]
        if r["labels"] not in ("ab", "ba"):
            raise ValueError("Invalid option mapping")
        if (d, k) in lookup:
            raise ValueError("Duplicate scene")
        lookup[d, k] = (r["labels"] == "ba") != control
        grouped[d][name].append(EvalItem(k, name, d, Path(r["context"]), Path(r["left"]), Path(r["right"])))
    requests = [r for d, systems in grouped.items() for r in requests_for(systems, d)]
    requests = [reverse_labels(r) if lookup[r.direction, r.sample_id] else r for r in requests]
    random.Random(SEED + int(control)).shuffle(requests)
    check_swap(requests)
    return requests
