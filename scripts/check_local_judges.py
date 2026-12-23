"""Blind diagnostics for two pointwise pilot runs and paired context controls.

No system rankings or example identifiers are published. The control generator
shifts contexts cyclically by one; the stored judgments identify the fixed output.
Positive differences mean the judge preferred the original context.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean, pstdev

from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM
from cosynth.eval.judges.protocol import ABSTAINED, SCORED
from cosynth.eval.judges.runner import read_judgments, record_key

PROBE = "scenario_plausibility"


def load_direction(root, direction):
    folder = root / direction
    plan = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    sizes, criteria, judges = plan["items_per_system"], plan["criteria"], set(plan["judges"])
    if plan["direction"] != direction or plan.get("pairwise_requests_per_judge", 0):
        raise ValueError(f"{direction}: expected a pointwise-only run in this direction")
    n = sizes[GROUND_TRUTH_SYSTEM]
    if n < 2 or set(sizes.values()) != {n} or not judges or PROBE not in criteria:
        raise ValueError(f"{direction}: need matched inputs, judges and the plausibility criterion")
    if (
        len(set(criteria)) != len(criteria)
        or sum(sizes.values()) * len(criteria) != plan["pointwise_requests_per_judge"]
    ):
        raise ValueError(f"{direction}: inconsistent pointwise counts in run.json")

    main = read_judgments(folder / "judgments.jsonl")
    controls = read_judgments(folder / "control.jsonl")
    ids = {r["sample_id"] for r in main}
    if len(ids) != n:
        raise ValueError(f"{direction}: input count differs from run.json")
    models = {}
    for rows, systems, metrics in ((main, sizes, criteria), (controls, [GROUND_TRUTH_SYSTEM], [PROBE])):
        expected = {(j, s, i, c) for j in judges for s in systems for i in ids for c in metrics}
        actual = {(r["judge_id"], r["system_id"], r["sample_id"], r["criterion"]) for r in rows}
        if actual != expected or len(rows) != len(expected):
            raise ValueError(f"{direction}: incomplete or unexpected judgments, check inputs and criteria")
        for r in rows:
            if r["direction"] != direction or r["kind"] != "pointwise" or r.get("system_first") is not None:
                raise ValueError(f"{direction}: mixed direction or non-pointwise judgments")
            if models.setdefault(r["judge_id"], r.get("judge_model")) != r.get("judge_model"):
                raise ValueError(f"{direction}: inconsistent judge model")
            if r["status"] == ABSTAINED:
                continue
            if r["status"] != SCORED or r.get("error") or not 1 - 1e-12 <= r["score"] <= 5 + 1e-12:
                raise ValueError(f"{direction}: failed or invalid judgment, retry the run")
            grade = r.get("text_score")
            if grade is not None and (type(grade) is not int or grade not in range(1, 6)):
                raise ValueError(f"{direction}: decoded grade outside 1 to 5")
    return main, controls, models


def variability(rows):
    scores = [r["score"] for r in rows if r["status"] == SCORED]
    counts = Counter(
        r["text_score"] for r in rows if r["status"] == SCORED and r.get("text_score") is not None
    )
    peak = max(counts.values(), default=0)
    return {
        "n": len(rows),
        "scored": len(scores),
        "abstained": len(rows) - len(scores),
        "score_sd": pstdev(scores) if scores else None,
        "n_decoded": counts.total(),
        "modal_grades": sorted(k for k, v in counts.items() if v == peak),
        "modal_percent": 100 * peak / counts.total() if counts else None,
    }


def sensitivity(rows, controls):
    def aligned(data):
        return {
            (r["direction"], r["sample_id"]): r["score"]
            for r in data
            if r["system_id"] == GROUND_TRUTH_SYSTEM and r["criterion"] == PROBE and r["status"] == SCORED
        }

    matched, shifted = aligned(rows), aligned(controls)
    keys = sorted(matched.keys() & shifted.keys())
    differences = [matched[k] - shifted[k] for k in keys]
    wins = sum(delta > 0 for delta in differences)
    ties = differences.count(0)
    return {
        "n": len(keys),
        "excluded": len(controls) - len(keys),
        "matched_mean": fmean(matched[k] for k in keys) if keys else None,
        "shifted_mean": fmean(shifted[k] for k in keys) if keys else None,
        "mean_difference": fmean(differences) if keys else None,
        "positive": wins,
        "ties": ties,
        "negative": len(keys) - wins - ties,
        "pair_accuracy": (wins + 0.5 * ties) / len(keys) if keys else None,
    }


def diagnostics(main, controls):
    judges = sorted({r["judge_id"] for r in main})
    per_judge = {}
    by_metric = defaultdict(lambda: defaultdict(dict))
    for judge in judges:
        rows = [r for r in main if r["judge_id"] == judge]
        tests = [r for r in controls if r["judge_id"] == judge]
        per_judge[judge] = {
            "regular": variability(rows),
            "control": variability(tests),
            "all": variability(rows + tests),
            "sensitivity": sensitivity(rows, tests),
        }
        for r in rows:
            grades = by_metric[r["criterion"]][judge]
            if r["status"] == SCORED:
                grades[r["direction"], r["system_id"], r["sample_id"]] = r["score"]
    agreement = {}
    for criterion, scores in sorted(by_metric.items()):
        agreement[criterion] = []
        for j, k in combinations(judges, 2):
            ids = sorted(scores[j].keys() & scores[k].keys())
            x, y = ([scores[name][i] for i in ids] for name in (j, k))
            rho = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
            agreement[criterion].append({"judges": [j, k], "n": len(ids), "spearman": rho})
    return {
        "n_regular": len(main),
        "n_controls": len(controls),
        "per_judge": per_judge,
        "agreement": agreement,
    }


def report(root, direction=None):
    main, controls, groups = [], [], {}
    panel, study = None, None
    for d in [direction] if direction else ["a2s", "s2a"]:
        rows, tests, models = load_direction(root, d)
        identifier = json.loads((root / d / "run.json").read_text(encoding="utf-8")).get("study")
        if panel is not None and (models != panel or identifier != study):
            raise ValueError("different studies or judge panels between directions")
        panel, study = models, identifier
        main.extend(rows)
        controls.extend(tests)
        groups[d] = diagnostics(rows, tests)
    return {
        "complete": True,
        "synthetic": any(r.get("judge_family") == "synthetic" for r in main + controls),
        "metric": PROBE,
        "difference": "matched - shifted",
        "tie_weight": 0.5,
        **groups,
        "global": diagnostics(main, controls),
    }


def repeatability(original, repeat):
    """Compare raw expected grades at fixed settings on exactly the same requests."""
    first = {record_key(r): r for r in original}
    second = {record_key(r): r for r in repeat}
    if not first or first.keys() != second.keys() or len(first) != len(original) or len(first) != len(repeat):
        raise ValueError("Unpaired or duplicate test-retest judgments")
    changes = defaultdict(list)
    for key, a in first.items():
        b = second[key]
        if (
            a["status"] != SCORED
            or b["status"] != SCORED
            or a["judge_family"] == "synthetic"
            or any(a[k] != b[k] for k in ("judge_family", "judge_model", "prompt_sha256", "method"))
        ):
            raise ValueError("Different models, prompts, methods or invalid scores")
        changes[a["judge_id"]].append(abs(a["score"] - b["score"]))
    return {
        j: {
            "n": len(v),
            "mean_absolute_difference": fmean(v),
            "max_absolute_difference": max(v),
            "exact_matches": v.count(0),
        }
        for j, v in changes.items()
    }


def compare_repeat(first, repeat, direction=None):
    from cosynth.eval.judges.summary import summarize_panel

    if first.resolve() == repeat.resolve():
        raise ValueError("Use a separate run for the repeated judgments")
    result = {}
    totals = [[], []]
    for d in [direction] if direction else ["a2s", "s2a"]:
        plans = [json.loads((root / d / "run.json").read_text(encoding="utf-8")) for root in (first, repeat)]
        if plans[0] != plans[1]:
            raise ValueError(f"Changed inputs, settings or files in {d}")
        (a, c1, _), (b, c2, _) = [load_direction(root, d) for root in (first, repeat)]
        result[d] = {"regular": repeatability(a, b), "controls": repeatability(c1, c2)}
        result[d]["by_system_criterion"] = summarize_panel(
            a,
            weights=plans[0]["weights"],
            retest_records=b,
            seed=42,
        )["test_retest"]["pointwise"]
        totals[0].extend(a)
        totals[1].extend(b)
    result["all_regular"] = repeatability(*totals)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/local_pilot/audio_panel"))
    parser.add_argument("--direction", choices=["s2a", "a2s"], help="For a single-direction study only")
    parser.add_argument("--initial", type=Path, help="Compare the repeat in --out to an earlier local panel")
    args = parser.parse_args()
    try:
        result = report(args.out, args.direction)
        if args.initial:
            result["repeatability"] = compare_repeat(args.initial, args.out, args.direction)
        target = args.out / "diagnostics.json"
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(target)


if __name__ == "__main__":
    main()
