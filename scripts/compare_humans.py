"""Compare anonymous listening scores to a panel on the same audio.

    python scripts/compare_humans.py --out outputs/panel/a2s --ratings ratings.jsonl \
        --system ours=cosynth_n8 --system paper_cascade=cascade

Run after eval_new.py summarize. Each --system maps a listening ID to the name
passed to eval_new.py run. Equal IDs and reference -> ground_truth are automatic.
Check that both sides use the same generated WAVs, including the same sampling run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM
from cosynth.eval.judges.runner import read_judgments
from cosynth.eval.judges.summary import (
    normalize_weights,
    panel_unit_scores,
    pointwise_scores,
    weighted_units,
)
from cosynth.eval.stats.correlation import kendall_tau, spearman_rho

# Other criteria already have identical names in both protocols.
CRITERIA = {
    "target_modality": "target_modality_success",
    "perceptual_quality": "perceptual_audio_quality",
    "expressive_delivery": "expressive_delivery_fit",
    "acoustic_fit": "contextual_acoustic_fit",
}


def agreement(human, automatic):
    """Descriptive correlations. Multiple systems on one input are not independent."""
    units = sorted(human.keys() & automatic.keys())
    x = [human[u] for u in units]
    y = [automatic[u] for u in units]
    valid = len(units) >= 3 and len(set(x)) > 1 and len(set(y)) > 1
    return {
        "n_units": len(units),
        "n_inputs": len({sample for _, sample in units}),
        "human_mean": float(np.mean(x)) if x else None,
        "spearman": spearman_rho(x, y).coefficient if valid else None,
        "kendall": kendall_tau(x, y).coefficient if valid else None,
    }


def manifest_study(plan):
    """An exported listening panel must come from a single study."""
    studies = set()
    for name, path in plan.get("systems", {}).items():
        expected = plan.get("manifest_sha256", {}).get(name)
        if expected:
            with Path(path).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"manifest changed since judging for system {name!r}")
        with Path(path).open(encoding="utf-8-sig") as stream:
            studies.update(json.loads(line).get("study") for line in stream if line.strip())
    if len(studies) > 1:
        raise ValueError("inconsistent study IDs in panel manifests")
    return next(iter(studies), None)


def compare_humans(records, ratings, *, system_map=None, weights=None, study=None):
    """Average raters within each (system, sample). Never export rater IDs."""
    if any(r.get("judge_family") == "synthetic" for r in records):
        raise ValueError("cannot compare synthetic judges with human ratings")
    directions = {r["direction"] for r in records}
    if len(directions) != 1:
        raise ValueError("expected judgments for exactly one direction")
    direction = directions.pop()
    judges = sorted({r["judge_id"] for r in records})
    criteria = sorted({r["criterion"] for r in records})
    weights = normalize_weights(criteria, weights)
    units = {(r["system_id"], r["sample_id"]) for r in records if r["kind"] == "pointwise"}
    systems = {s for s, _ in units}
    if not systems:
        raise ValueError("no pointwise judgments")
    aliases = {"reference": GROUND_TRUTH_SYSTEM, **(system_map or {})}
    listeners = set()
    latest = {}
    unmatched = defaultdict(int)
    names = {}
    skipped = 0
    observed_studies = set()
    for row in ratings:
        if row["direction"] != direction:
            continue
        if study is not None and row.get("study") != study:
            skipped += 1
            continue
        name = row["system"]
        system = aliases.get(name, name)
        unit = system, row["sample_id"]
        if unit not in units:
            unmatched[name] += 1
            continue
        if names.setdefault(system, name) != name:
            raise ValueError(f"multiple listening systems mapped to {system!r}")
        observed_studies.add(row.get("study"))
        rater = row["rater"]
        listeners.add(rater)
        latest[rater, unit] = row
    if skipped and not latest:
        raise ValueError("no ratings match the study ID in the panel manifests")
    if len(observed_studies) > 1:
        raise ValueError("multiple listening studies found. Use the matching study manifests")
    if not latest or not set(names).difference({GROUND_TRUTH_SYSTEM}):
        raise ValueError("no generated clips matched. Check sample IDs and --system LISTENING_ID=PANEL_ID")
    missing = set(system_map or {}) - set(names.values())
    if missing:
        raise ValueError(f"unmatched listening system mappings: {sorted(missing)}")

    votes = defaultdict(lambda: defaultdict(list))
    # A listener rates a shared WAV only once. For system-wise comparisons
    # both choices inherit that rating, while the pooled result stays unique.
    shared = {}
    for (_, unit), row in latest.items():
        for name in row.get("shared_with", []):
            system = aliases.get(name, name)
            copy_unit = system, unit[1]
            if copy_unit in units:
                if names.setdefault(system, name) != name or shared.setdefault(copy_unit, unit) != unit:
                    raise ValueError("conflicting shared ratings")
        scores = {CRITERIA.get(k, k): v for k, v in row["scores"].items()}
        for criterion in criteria:
            if criterion not in scores or scores[criterion] not in range(1, 6):
                raise ValueError(f"missing or invalid listening criterion {criterion!r}")
            votes[criterion][unit].append(scores[criterion])
        if row["overall"] not in range(101):
            raise ValueError("invalid overall listening score")
        votes["overall"][unit].append(row["overall"])

    raw = {c: pointwise_scores(records, c, judges) for c in criteria}
    panel = {c: panel_unit_scores(raw[c]) for c in criteria}
    panel["overall"] = weighted_units(panel, weights)
    raw["overall"] = {j: weighted_units({c: raw[c][j] for c in criteria}, weights) for j in judges}
    results = {}
    for criterion, by_unit in votes.items():
        human = {u: float(np.mean(scores)) for u, scores in by_unit.items()}
        if shared.keys() & human.keys():
            raise ValueError("a shared recording also has a separate rating")
        by_system = {**human, **{u: human[owner] for u, owner in shared.items()}}
        results[criterion] = {
            "panel": agreement(human, panel[criterion]),
            "per_judge": {j: agreement(human, raw[criterion][j]) for j in judges},
            "panel_per_system": {
                s: agreement({u: x for u, x in by_system.items() if u[0] == s}, panel[criterion])
                for s in names
            },
        }
    return {
        "direction": direction,
        "study": next(iter(observed_studies)),
        "study_verified": study is not None,
        "excluded_other_studies": skipped,
        "n_listeners": len(listeners),
        "n_ratings": len(latest),
        **({"shared_system_units": len(shared)} if shared else {}),
        "n_inputs": len({unit[1] for _, unit in latest}),
        "system_map": {v: k for k, v in names.items()},
        "unmatched_ratings_by_listening_system": dict(unmatched),
        "unmatched_panel_systems": sorted(systems - names.keys()),
        "weights": weights,
        "per_criterion": {c: results[c] for c in criteria},
        "overall": results["overall"],
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="panel directory containing summary.json")
    parser.add_argument("--ratings", type=Path, required=True, help="listening ratings.jsonl")
    parser.add_argument("--system", action="append", default=[], metavar="LISTENING_ID=PANEL_ID")
    args = parser.parse_args()
    aliases = {}
    for item in args.system:
        src, _, dest = item.partition("=")
        if not src or not dest or src in aliases:
            parser.error(f"expected one LISTENING_ID=PANEL_ID per system, got {item!r}")
        aliases[src] = dest
    try:
        summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
        plan = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
        if summary.get("synthetic") or summary.get("mode") == "synthetic" or plan.get("mode") == "synthetic":
            raise ValueError("cannot compare synthetic judges with human ratings")
        counts = summary.get("run_counts", {})
        if not counts.get("initial", {}).get("complete") or any(not c["complete"] for c in counts.values()):
            raise ValueError("panel incomplete or unverified. Finish scoring and run eval_new.py summarize")
        records = read_judgments(args.out / "judgments.jsonl")
        if len(records) != counts["initial"]["expected"] or any(r["status"] == "failed" for r in records):
            raise ValueError("incomplete panel or stale summary. Re-run eval_new.py summarize")
        with args.ratings.open(encoding="utf-8") as stream:
            results = compare_humans(
                records,
                (json.loads(line) for line in stream if line.strip()),
                system_map=aliases,
                weights=summary["weights"],
                study=manifest_study(plan),
            )
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if not results["study_verified"]:
        print("No study ID in these manifests. Check the recording versions manually.")
    if results["excluded_other_studies"]:
        print(f"Excluded {results['excluded_other_studies']} ratings without a matching study ID.")
    output = args.out / "human_agreement.json"
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{results['n_listeners']} listeners, {results['n_inputs']} inputs, {results['n_ratings']} ratings")
    print(f"Overall panel agreement {results['overall']['panel']}")
    print(f"Report {output}")


if __name__ == "__main__":
    main()
