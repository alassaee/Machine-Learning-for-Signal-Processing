"""Turn judgment records into panel results.

Pure function of the records written by :func:`cosynth.eval.judges.runner.run_panel`.

* Per judge: mean raw score per system with a bootstrap CI over samples.
* Panel: each judge's scores are z-normalized over all (system, sample) units pooled
  across systems, then averaged across judges. Only units scored by every judge are used,
  so a judge that failed on some items cannot shift the panel on the others.
* Robustness: rankings with each judge left out, and Krippendorff's alpha (interval).
* Pairwise: position-debiased win-rate against the reference system, plus the share of
  verdicts that favour the first slot and the share of samples whose winner survives
  swapping the order.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM
from cosynth.eval.judges.protocol import SCORED
from cosynth.eval.scoring.agreement import krippendorff_alpha
from cosynth.eval.scoring.panel import aggregate_panel, leave_one_judge_out
from cosynth.eval.scoring.win_rate import PairwiseVerdict, system_points
from cosynth.eval.stats.bootstrap import bootstrap_ci

Unit = tuple[str, str]  # (system_id, sample_id)


def summarize_panel(
    records: Iterable[Mapping],
    *,
    reference_system: str = GROUND_TRUTH_SYSTEM,
    n_bootstrap: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict:
    records = list(records)
    pointwise = [r for r in records if r["kind"] == "pointwise"]
    pairwise = [r for r in records if r["kind"] == "pairwise"]
    judges = _ordered(r["judge_id"] for r in records)
    systems = _ordered(r["system_id"] for r in records)
    criteria = _ordered(r["criterion"] for r in records)
    ci = {"n_bootstrap": n_bootstrap, "level": level, "seed": seed}

    per_criterion: dict[str, dict] = {}
    panel_units: dict[str, dict[Unit, float]] = {}
    judge_units: dict[str, dict[str, dict[Unit, float]]] = defaultdict(dict)
    pair_points: dict[str, dict[str, dict[Unit, float]]] = {}
    for criterion in criteria:
        scores = _pointwise_scores(pointwise, criterion, judges)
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

    return {
        "judges": _judge_meta(records, judges),
        "systems": systems,
        "criteria": criteria,
        "reference_system": reference_system,
        "bootstrap": ci,
        "per_criterion": per_criterion,
        "overall": {
            "panel": _overall(panel_units, criteria, systems, ci),
            "per_judge": {
                j: _overall(judge_units[j], criteria, systems, ci) for j in judges
            },
            "pairwise_panel": _overall(pair_points, criteria, systems, ci) if pair_points else None,
        },
    }


def _pointwise_scores(records: Sequence[Mapping], criterion: str, judges: Sequence[str]) -> dict[str, dict[Unit, float]]:
    scores: dict[str, dict[Unit, float]] = {j: {} for j in judges}
    for r in records:
        if r["criterion"] != criterion or r["status"] != SCORED or r.get("score") is None:
            continue
        scores[r["judge_id"]][(r["system_id"], r["sample_id"])] = float(r["score"])
    return scores


def _per_system(scores: Mapping[Unit, float], systems: Sequence[str], ci: Mapping) -> dict[str, dict | None]:
    out: dict[str, dict | None] = {}
    for system in systems:
        values = [v for (s, _), v in sorted(scores.items()) if s == system]
        out[system] = _describe(values, ci)
    return out


def _panel(scores: Mapping[str, Mapping[Unit, float]], judges: Sequence[str], systems: Sequence[str], ci: Mapping) -> dict:
    units = sorted(set.intersection(*(set(scores[j]) for j in judges))) if judges else []
    if not units:
        return {"summary": None, "units": {}}
    arrays = {j: np.array([scores[j][u] for u in units]) for j in judges}
    panel = aggregate_panel(arrays)["panel"]
    unit_scores = dict(zip(units, panel.tolist()))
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
            out[name] = krippendorff_alpha(data, level="interval")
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
        verdicts[r["judge_id"]][(r["system_id"], r["sample_id"])][bool(r["system_first"])] = PairwiseVerdict(r["verdict"])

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
            "win_rate": {s: _describe([v for (sys, _), v in sorted(points.items()) if sys == s], ci) for s in compared},
            "order_consistency": {s: (float(np.mean(consistent[s])) if consistent[s] else None) for s in compared},
            "first_slot_rate": (
                float(np.mean([v is PairwiseVerdict.FIRST for v in decisive])) if decisive else None
            ),
            "tie_rate": float(np.mean([v is PairwiseVerdict.TIE for v in all_verdicts])) if all_verdicts else None,
            "n_verdicts": len(all_verdicts),
        }

    units = sorted(set.intersection(*(set(judge_points[j]) for j in judges))) if judges else []
    panel_units = {u: float(np.mean([judge_points[j][u] for j in judges])) for u in units}
    summary = {
        "per_judge": per_judge,
        "panel_win_rate": {s: _describe([v for (sys, _), v in sorted(panel_units.items()) if sys == s], ci) for s in compared},
        "n_units": len(units),
    }
    return {"summary": summary, "panel_units": panel_units}


def _overall(units_by_criterion: Mapping[str, Mapping[Unit, float]], criteria: Sequence[str], systems: Sequence[str], ci: Mapping) -> dict | None:
    present = [c for c in criteria if units_by_criterion.get(c)]
    if len(present) != len(criteria):
        return None
    units = sorted(set.intersection(*(set(units_by_criterion[c]) for c in criteria)))
    if not units:
        return None
    unit_scores = {u: float(np.mean([units_by_criterion[c][u] for c in criteria])) for u in units}
    return {
        "n_units": len(units),
        "per_system": _per_system(unit_scores, systems, ci),
        "ranking": _ranking(unit_scores, systems),
    }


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
        meta.setdefault(r["judge_id"], {"judge_id": r["judge_id"], "family": r.get("judge_family"), "model": r.get("judge_model")})
    return [meta[j] for j in judges]


def _ordered(values: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(value, None)
    return list(seen)
