"""Compare the local judges with anonymized listening means for the first study."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from cosynth.eval.judges.runner import read_judgments
from cosynth.eval.judges.summary import normalize_weights, panel_unit_scores, pointwise_scores, weighted_units
from scripts.compare_humans import CRITERIA

DATA = ROOT / "results/juges"
PLAN = json.loads((DATA / "protocole.json").read_text(encoding="utf-8"))
JUDGES = ("qwen25", "voxtral", "gemma4")
COLUMNS = {criterion: column for column, criterion in CRITERIA.items()}


def rating_key(row):
    return row["system_id"], row["sample_id"], row["criterion"]


def check_score(row, judge, direction):
    if (
        row["judge_id"] != judge
        or row["direction"] != direction
        or row["status"] != "scored"
        or row["judge_model"] != PLAN["models"][judge]["model"]
        or row["method"] != "expected_grade"
    ):
        raise ValueError("Unexpected judgment")
    probs = row["probs"]
    expected = sum(i * p for i, p in enumerate(probs, 1))
    if (
        len(probs) != 5
        or min(probs) < 0
        or not math.isclose(sum(probs), 1)
        or not math.isclose(row["score"], expected)
    ):
        raise ValueError("Invalid grade probabilities")


def collect(direction, group, replay=None):
    name = f"{direction}_{group}"
    expected = json.loads((DATA / "consignes" / f"{name}.json").read_text(encoding="utf-8"))
    keys = {rating_key(row): row["original_sha256"] for row in expected}
    originals = read_judgments(DATA / f"{name}.jsonl")
    merged = []
    for judge in JUDGES:
        rows = [r for r in originals if r["judge_id"] == judge]
        if {rating_key(r): r["prompt_sha256"] for r in rows} != keys:
            raise ValueError(f"Changed prompts for {judge}")
        if replay and (replay / judge).is_dir():
            rows = read_judgments(replay / judge / f"{name}.jsonl")
        if len(rows) != len(expected) or set(map(rating_key, rows)) != set(keys):
            raise ValueError(f"Incomplete judgments for {judge}")
        for row in rows:
            check_score(row, judge, direction)
        merged.extend(rows)
    return merged


def human_scores(direction):
    with (ROOT / "results/moyennes.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["direction"] == direction]
    human = {}
    for row in rows:
        name = "ground_truth" if row["system"] == "reference" else row["system"]
        sample = PLAN["cases"][direction][int(row["scene"]) - 1]
        human[name, sample] = row
    if len(human) != 30 or any(r["n"] != "5" for r in rows):
        raise ValueError("Incomplete human ratings")
    return human


def compare(direction, replay=None):
    rows = collect(direction, "notes", replay)
    controls = collect(direction, "controles", replay)
    human = human_scores(direction)
    criteria = sorted(PLAN["weights"][direction])
    weights = normalize_weights(criteria, PLAN["weights"][direction])
    raw = {c: pointwise_scores(rows, c, JUDGES) for c in criteria}
    scores = {j: {c: raw[c][j] for c in criteria} for j in JUDGES}
    for n in (2, 3):
        scores[f"panel_{n}"] = {c: panel_unit_scores({j: raw[c][j] for j in JUDGES[:n]}) for c in criteria}
    agreement = {}
    for judge, values in scores.items():
        values["overall"] = weighted_units(values, weights)
        agreement[judge] = {}
        for criterion, units in values.items():
            if set(units) != set(human):
                raise ValueError("Mismatched audio samples")
            column = COLUMNS.get(criterion, criterion)
            x = [float(human[k][column]) for k in sorted(units)]
            y = [units[k] for k in sorted(units)]
            valid = len(set(y)) > 1 and len(set(x)) > 1
            agreement[judge][criterion] = float(spearmanr(x, y).statistic) if valid else None
    sensitivity = {}
    for judge in JUDGES:
        diff = [
            raw["scenario_plausibility"][judge][r["system_id"], r["sample_id"]] - r["score"]
            for r in controls
            if r["judge_id"] == judge
        ]
        sensitivity[judge] = {"n": len(diff), "positive": sum(d > 0 for d in diff), "zero": diff.count(0)}
    return {
        "spearman": agreement,
        "context": sensitivity,
        "digits": {j: dict(Counter(r["text_score"] for r in rows if r["judge_id"] == j)) for j in JUDGES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Use new results for judges present in this directory")
    args = parser.parse_args()
    if args.replay and not any((args.replay / j).is_dir() for j in JUDGES):
        parser.error("No replay folders found")
    print(json.dumps({d: compare(d, args.replay) for d in PLAN["cases"]}, indent=2, allow_nan=False))
