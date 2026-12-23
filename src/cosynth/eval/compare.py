"""Compare SpeechAudioLM and panel grades and rankings on fixed outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from cosynth.eval.stats.correlation import kendall_tau, spearman_rho


def anchor_agreement(
    paper_scores: Mapping[str, Mapping[str, float | None]],
    records: Sequence[Mapping],
    *,
    judge_id: str,
    system_id: str,
) -> dict[str, dict]:
    """Compare the decoded and expected grades to SpeechAudioLM for each criterion.

    ``paper_scores`` is ``sample_id -> criterion -> score`` from the paper's G-Eval manifest.
    """
    by_criterion: dict[str, dict[str, Mapping]] = {}
    for record in records:
        if (
            record["kind"] == "pointwise"
            and record["judge_id"] == judge_id
            and record["system_id"] == system_id
        ):
            by_criterion.setdefault(record["criterion"], {})[record["sample_id"]] = record
    out: dict[str, dict] = {}
    for criterion, by_sample in by_criterion.items():
        paper, text, expected = [], [], []
        for sample_id, record in by_sample.items():
            reference = (paper_scores.get(sample_id) or {}).get(criterion)
            if reference is None or record.get("text_score") is None:
                continue
            paper.append(float(reference))
            text.append(float(record["text_score"]))
            expected.append(float(record["score"]) if record.get("score") is not None else np.nan)
        if not paper:
            out[criterion] = {"n": 0}
            continue
        reference_scores = np.array(paper)
        text_scores = np.array(text)
        expected_scores = np.array(expected)
        out[criterion] = {
            "n": int(reference_scores.size),
            "exact_match_rate": float(np.mean(reference_scores == text_scores)),
            "mean_abs_diff_text": float(np.mean(np.abs(reference_scores - text_scores))),
            "spearman_text": _safe(spearman_rho, reference_scores, text_scores),
            "spearman_expected": _safe(spearman_rho, reference_scores, expected_scores),
        }
    return out


def compare_systems(
    columns: Mapping[str, Mapping[str, float]],
    *,
    higher_is_better: Mapping[str, bool],
) -> dict:
    """``columns``: column name -> system -> score. Returns rankings and pairwise τ.

    Lower-is-better columns (FAD, KAD, WER) are negated before ranking so τ = +1 always
    means "the two columns order systems the same way".
    """
    names = list(columns)
    systems = sorted(set().union(*(set(columns[c]) for c in names))) if names else []
    oriented = {
        c: {s: (v if higher_is_better.get(c, True) else -v) for s, v in columns[c].items() if v is not None}
        for c in names
    }
    rankings = {c: sorted(oriented[c], key=lambda s: -oriented[c][s]) for c in names}
    tau: dict[str, dict[str, dict | None]] = {}
    for a in names:
        tau[a] = {}
        for b in names:
            shared = sorted(set(oriented[a]) & set(oriented[b]))
            x = [oriented[a][s] for s in shared]
            y = [oriented[b][s] for s in shared]
            tau[a][b] = _safe(kendall_tau, np.array(x), np.array(y)) if len(shared) >= 3 else None
    return {
        "systems": systems,
        "table": {s: {c: columns[c].get(s) for c in names} for s in systems},
        "rankings": rankings,
        "kendall_tau": tau,
    }


def panel_columns(summary: Mapping, *, prefix: str = "new") -> dict[str, dict[str, float]]:
    """Flatten a :func:`summarize_panel` result into ranking columns."""
    out: dict[str, dict[str, float]] = {}
    overall = summary.get("overall") or {}
    panel = overall.get("panel")
    if panel:
        out[f"{prefix}.panel_z"] = _means(panel["per_system"])
    for judge, block in (overall.get("per_judge") or {}).items():
        if block:
            out[f"{prefix}.{judge}"] = _means(block["per_system"])
    pairwise = overall.get("pairwise_panel")
    if pairwise:
        out[f"{prefix}.win_rate"] = _means(pairwise["per_system"])
    return out


def _means(per_system: Mapping[str, Mapping | None]) -> dict[str, float]:
    return {s: float(v["mean"]) for s, v in per_system.items() if v}


def _safe(fn, x: np.ndarray, y: np.ndarray) -> dict | None:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    result = fn(x, y)
    return {"coefficient": result.coefficient, "pvalue": result.pvalue, "n": result.n}
