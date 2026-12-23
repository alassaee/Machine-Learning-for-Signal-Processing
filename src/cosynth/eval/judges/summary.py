"""Summarize grades, agreement and paired preferences from the judgment log.

The panel standardizes each judge's scores across systems and samples, using
only entries scored by every judge. Individual summaries use all valid scores.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from itertools import combinations

import numpy as np

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM
from cosynth.eval.judges.protocol import ABSTAINED, FAILED, SCORED, checked_record
from cosynth.eval.judges.reliability import test_retest
from cosynth.eval.scoring.agreement import krippendorff_alpha
from cosynth.eval.scoring.panel import aggregate_panel, leave_one_judge_out
from cosynth.eval.scoring.win_rate import PairwiseVerdict, system_points
from cosynth.eval.stats.bootstrap import bootstrap_ci
from cosynth.eval.stats.wilcoxon_holm import paired_wilcoxon_holm

Unit = tuple[str, str]  # (system_id, sample_id)


def summarize_panel(
    records: Iterable[Mapping],
    *,
    reference_system: str = GROUND_TRUTH_SYSTEM,
    n_bootstrap: int = 2000,
    level: float = 0.95,
    seed: int = 0,
    weights: Mapping[str, float] | None = None,
    retest_records: Iterable[Mapping] | None = None,
) -> dict:
    records = [checked_record(r) for r in records]
    repeat = [checked_record(r) for r in retest_records] if retest_records is not None else None
    if len({r.get("direction") for r in records + (repeat or [])}) > 1:
        raise ValueError("summarize one direction at a time")
    pointwise = [r for r in records if r["kind"] == "pointwise"]
    pairwise = [r for r in records if r["kind"] == "pairwise"]
    judges = _ordered(r["judge_id"] for r in records)
    systems = _ordered(r["system_id"] for r in records)
    criteria = _ordered(r["criterion"] for r in records)
    weights = normalize_weights(criteria, weights)
    ci = {"n_bootstrap": n_bootstrap, "level": level, "seed": seed}

    per_criterion: dict[str, dict] = {}
    panel_units: dict[str, dict[Unit, float]] = {}
    judge_units: dict[str, dict[str, dict[Unit, float]]] = defaultdict(dict)
    pair_points: dict[str, dict[str, dict[Unit, float]]] = {}
    for criterion in criteria:
        scores = pointwise_scores(pointwise, criterion, judges)
        for judge in judges:
            judge_units[judge][criterion] = scores[judge]
        block = {
            "status_counts": _status_counts(r for r in pointwise if r["criterion"] == criterion),
            "per_judge": {j: _per_system(scores[j], systems, ci) for j in judges},
            "agreement": _agreement(scores, judges),
        }
        panel = _panel(scores, judges, systems, ci)
        block["panel"] = panel["summary"]
        panel_units[criterion] = panel["units"]
        if pairwise:
            pair = _pairwise(pairwise, criterion, judges, systems, reference_system, ci)
            block["pairwise"] = pair["summary"]
            pair_points[criterion] = pair["panel_units"]
        per_criterion[criterion] = block

    combined = weighted_units(panel_units, weights)
    return {
        "judges": _judge_meta(records, judges),
        "synthetic": any(r.get("judge_family") == "synthetic" for r in records),
        "systems": systems,
        "criteria": criteria,
        "weights": weights,
        "coverage": _coverage(records, judges),
        "test_retest": _retest(pointwise, repeat, judges) if repeat is not None else None,
        "paired_comparisons": _contrasts(panel_units, combined, systems, ci),
        "reference_system": reference_system,
        "bootstrap": ci,
        "per_criterion": per_criterion,
        "overall": {
            "panel": _overall(combined, systems, ci),
            "per_judge": {j: _overall(weighted_units(judge_units[j], weights), systems, ci) for j in judges},
            "pairwise_panel": _overall(weighted_units(pair_points, weights), systems, ci),
        },
    }


def pointwise_scores(
    records: Sequence[Mapping], criterion: str, judges: Sequence[str]
) -> dict[str, dict[Unit, float]]:
    """Raw scores keyed by (system, sample) for comparison with human ratings."""
    scores: dict[str, dict[Unit, float]] = {j: {} for j in judges}
    for r in records:
        if r["kind"] != "pointwise" or r["criterion"] != criterion or r["status"] != SCORED:
            continue
        scores[r["judge_id"]][(r["system_id"], r["sample_id"])] = float(r["score"])
    return scores


def _per_system(scores: Mapping[Unit, float], systems: Sequence[str], ci: Mapping) -> dict[str, dict | None]:
    out: dict[str, dict | None] = {}
    for system in systems:
        values = [v for (s, _), v in sorted(scores.items()) if s == system]
        out[system] = _describe(values, ci)
    return out


def panel_unit_scores(scores: Mapping[str, Mapping[Unit, float]]) -> dict[Unit, float]:
    """Normalize on complete cases across all systems, before human-rating joins."""
    units = sorted(set.intersection(*(set(values) for values in scores.values()))) if scores else []
    if not units:
        return {}
    panel = aggregate_panel({j: [values[u] for u in units] for j, values in scores.items()})["panel"]
    return dict(zip(units, panel.tolist()))


def _panel(
    scores: Mapping[str, Mapping[Unit, float]], judges: Sequence[str], systems: Sequence[str], ci: Mapping
) -> dict:
    unit_scores = panel_unit_scores(scores)
    units = list(unit_scores)
    if not units:
        return {"summary": None, "units": {}}
    arrays = {j: np.array([scores[j][u] for u in units]) for j in judges}
    summary = {
        "n_units": len(units),
        "per_system": _per_system(unit_scores, systems, ci),
        "ranking": _ranking(unit_scores, systems),
        "per_judge_ranking": {j: _ranking(dict(zip(units, arrays[j].tolist())), systems) for j in judges},
    }
    if len(judges) >= 2:
        loo = leave_one_judge_out(arrays)
        loo_rankings = {j: _ranking(dict(zip(units, values.tolist())), systems) for j, values in loo.items()}
        summary["leave_one_judge_out"] = loo_rankings
        summary["ranking_stable_leave_one_out"] = all(r == summary["ranking"] for r in loo_rankings.values())
    return {"summary": summary, "units": unit_scores}


def _agreement(scores: Mapping[str, Mapping[Unit, float]], judges: Sequence[str]) -> dict | None:
    if len(judges) < 2:
        return None
    units = sorted(set().union(*(set(scores[j]) for j in judges)))
    if not units:
        return None
    raw = np.array([[scores[j].get(u, np.nan) for u in units] for j in judges], dtype=np.float64)
    z = np.full_like(raw, np.nan)
    for row in range(raw.shape[0]):
        mask = ~np.isnan(raw[row])
        if mask.sum() > 1 and raw[row, mask].std() > 0:
            z[row, mask] = (raw[row, mask] - raw[row, mask].mean()) / raw[row, mask].std()
        elif mask.any():
            z[row, mask] = 0.0
    out = {"n_units": len(units)}
    for name, data in (("alpha_interval_raw", raw), ("alpha_interval_z", z)):
        try:
            alpha = krippendorff_alpha(data, level="interval")
            out[name] = alpha if np.isfinite(alpha) and np.nanmax(data) > np.nanmin(data) else None
        except ValueError:
            out[name] = None
    return out


def _pairwise(
    records: Sequence[Mapping],
    criterion: str,
    judges: Sequence[str],
    systems: Sequence[str],
    reference: str,
    ci: Mapping,
) -> dict:
    verdicts: dict[str, dict[Unit, dict[bool, PairwiseVerdict]]] = {j: defaultdict(dict) for j in judges}
    for r in records:
        if r["criterion"] != criterion or r["status"] != SCORED or r.get("verdict") is None:
            continue
        verdicts[r["judge_id"]][(r["system_id"], r["sample_id"])][bool(r["system_first"])] = PairwiseVerdict(
            r["verdict"]
        )

    compared = [s for s in systems if s != reference]
    per_judge: dict[str, dict] = {}
    judge_points: dict[str, dict[Unit, float]] = {}
    for judge in judges:
        points: dict[Unit, float] = {}
        consistent: dict[str, list[bool]] = defaultdict(list)
        all_verdicts = [v for orders in verdicts[judge].values() for v in orders.values()]
        for unit, orders in verdicts[judge].items():
            if True not in orders or False not in orders:
                continue
            p_first = system_points(orders[True], system_is_first=True)
            p_second = system_points(orders[False], system_is_first=False)
            points[unit] = 0.5 * (p_first + p_second)
            consistent[unit[0]].append(p_first == p_second)
        judge_points[judge] = points
        decisive = [v for v in all_verdicts if v is not PairwiseVerdict.TIE]
        per_judge[judge] = {
            "win_rate": {
                s: _describe([v for (sys, _), v in sorted(points.items()) if sys == s], ci) for s in compared
            },
            "order_consistency": {
                s: (float(np.mean(consistent[s])) if consistent[s] else None) for s in compared
            },
            "first_slot_rate": (
                float(np.mean([v is PairwiseVerdict.FIRST for v in decisive])) if decisive else None
            ),
            "tie_rate": float(np.mean([v is PairwiseVerdict.TIE for v in all_verdicts]))
            if all_verdicts
            else None,
            "n_verdicts": len(all_verdicts),
        }

    units = sorted(set.intersection(*(set(judge_points[j]) for j in judges))) if judges else []
    panel_units = {u: float(np.mean([judge_points[j][u] for j in judges])) for u in units}
    summary = {
        "per_judge": per_judge,
        "panel_win_rate": {
            s: _describe([v for (sys, _), v in sorted(panel_units.items()) if sys == s], ci) for s in compared
        },
        "n_units": len(units),
    }
    return {"summary": summary, "panel_units": panel_units}


def normalize_weights(criteria: Sequence[str], weights: Mapping[str, float] | None) -> dict[str, float]:
    if weights is None:
        weights = {c: 1.0 for c in criteria}
    if set(weights) != set(criteria):
        raise ValueError("weights must specify exactly the criteria scored")
    values = {c: float(weights[c]) for c in criteria}
    total = sum(values.values())
    if not np.isfinite(total) or any(w <= 0 for w in values.values()):
        raise ValueError("weights must be positive and finite")
    return {c: w / total for c, w in values.items()}


def weighted_units(
    units_by_criterion: Mapping[str, Mapping[Unit, float]], weights: Mapping[str, float]
) -> dict[Unit, float]:
    """Combine normalized weights only where *all* required criteria are scored."""
    if not weights or not all(units_by_criterion.get(c) for c in weights):
        return {}
    units = sorted(set.intersection(*(set(units_by_criterion[c]) for c in weights)))
    return {u: sum(w * units_by_criterion[c][u] for c, w in weights.items()) for u in units}


def _overall(unit_scores: Mapping[Unit, float], systems: Sequence[str], ci: Mapping) -> dict | None:
    if not unit_scores:
        return None
    return {
        "n_units": len(unit_scores),
        "per_system": _per_system(unit_scores, systems, ci),
        "ranking": _ranking(unit_scores, systems),
    }


def _coverage(records: Sequence[Mapping], judges: Sequence[str]) -> dict:
    """Missing counts are relative to requests observed for at least one judge."""
    result = {}
    for kind in ("pointwise", "pairwise"):
        keys = set()
        counts = defaultdict(Counter)
        for r in records:
            if r["kind"] == kind:
                keys.add((r["system_id"], r["sample_id"], r["criterion"], r.get("system_first")))
                counts[r["judge_id"]][r["status"]] += 1
        result[kind] = {
            judge: {
                "recorded": counts[judge].total(),
                "missing": len(keys) - counts[judge].total(),
                "scored": counts[judge][SCORED],
                "failed": counts[judge][FAILED],
                "abstained": counts[judge][ABSTAINED],
            }
            for judge in judges
        }
    return result


def _contrasts(by_criterion: Mapping, overall: Mapping, systems: Sequence[str], ci: Mapping) -> dict:
    """Pair by input, holding the fitted panel z scales fixed during bootstrap.

    Holm covers the family of all tested pointwise panel contrasts, including the
    weighted overall score. With one criterion the overall would duplicate that test.
    """
    targets = list(by_criterion.items())
    if len(targets) > 1:
        targets.append((None, overall))
    rows, pairs = [], []
    for criterion, scores in targets:
        by_system = {s: {} for s in systems}
        for (system, sample), value in scores.items():
            by_system[system][sample] = value
        for a, b in combinations(systems, 2):
            x, y = by_system[a], by_system[b]
            ids = sorted(x.keys() & y.keys())
            differences = [x[i] - y[i] for i in ids]
            stats = _describe(differences, ci) or {}
            if len(ids) >= 2:
                # Remove numerical noise before ranking equal absolute differences.
                pairs.append((str(len(rows)), np.round(differences, 12), np.zeros(len(ids))))
            rows.append(
                {
                    "criterion": criterion,
                    "system_a": a,
                    "system_b": b,
                    "n": len(ids),
                    "mean_diff": stats.get("mean"),
                    "ci_low": stats.get("ci_low"),
                    "ci_high": stats.get("ci_high"),
                    "statistic": None,
                    "pvalue": None,
                    "pvalue_holm": None,
                    "reject_holm": None,
                }
            )
    if pairs:
        for result in paired_wilcoxon_holm(pairs):
            rows[int(result.label)].update(
                statistic=result.statistic,
                pvalue=result.pvalue,
                pvalue_holm=result.pvalue_holm,
                reject_holm=result.reject_holm,
            )
    return {
        "metric": "pointwise_panel_z",
        "difference": "system_a - system_b",
        "test": "two-sided paired Wilcoxon",
        "correction": "Holm",
        "alpha": 0.05,
        "family_size": len(pairs),
        "contrasts": rows,
    }


def _retest(first: Sequence[Mapping], repeat: Sequence[Mapping], judges: Sequence[str]) -> dict:
    """Compare raw pointwise scores, never pooling different systems as independent inputs."""

    def group(records):
        groups = defaultdict(dict)
        for r in records:
            if r["kind"] == "pointwise" and r["status"] == SCORED:
                groups[(r["judge_id"], r["system_id"], r["criterion"])][r["sample_id"]] = r
        return groups

    before, after = group(first), group(repeat)
    results = []
    for key in sorted(before.keys() | after.keys()):
        judge, system, criterion = key
        a, b = before[key], after[key]
        ids = sorted(a.keys() & b.keys())
        if any(a[i].get(k) != b[i].get(k) for i in ids for k in ("judge_model", "prompt_sha256")):
            raise ValueError(f"changed model or prompt in retest of {key}")
        stats = None
        if len(ids) >= 2:
            x, y = ({i: data[i]["score"] for i in ids} for data in (a, b))
            stats = asdict(test_retest(x, y))
            if stats["spearman"] is not None and not np.isfinite(stats["spearman"]):
                stats["spearman"] = None
        results.append(
            {
                "judge_id": judge,
                "system_id": system,
                "criterion": criterion,
                "n_matched": len(ids),
                "stats": stats,
            }
        )
    return {"coverage": _coverage(repeat, judges), "difference": "first - retest", "pointwise": results}


def _describe(values: Sequence[float], ci: Mapping) -> dict | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1:
        return {"mean": float(arr[0]), "ci_low": None, "ci_high": None, "n": 1}
    interval = bootstrap_ci(arr, n_bootstrap=ci["n_bootstrap"], level=ci["level"], seed=ci["seed"])
    return {"mean": interval.estimate, "ci_low": interval.low, "ci_high": interval.high, "n": int(arr.size)}


def _ranking(unit_scores: Mapping[Unit, float], systems: Sequence[str]) -> list[str]:
    means = {}
    for system in systems:
        values = [v for (s, _), v in unit_scores.items() if s == system]
        if values:
            means[system] = float(np.mean(values))
    return sorted(means, key=lambda s: (-means[s], systems.index(s)))


def _status_counts(records: Iterable[Mapping]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in records:
        counts[r["judge_id"]][r["status"]] += 1
    return {j: dict(c) for j, c in counts.items()}


def _judge_meta(records: Sequence[Mapping], judges: Sequence[str]) -> list[dict]:
    meta = {}
    for r in records:
        meta.setdefault(
            r["judge_id"],
            {"judge_id": r["judge_id"], "family": r.get("judge_family"), "model": r.get("judge_model")},
        )
    return [meta[j] for j in judges]


def _ordered(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))
