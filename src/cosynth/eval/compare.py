"""Compare Eval-paper and Eval-new on the same frozen generation outputs.

Two questions:

* Anchor check: does Eval-new's Qwen judge reproduce the paper's Qwen scores sample by
  sample? Same model, same prompt, greedy decoding, so the text grades should match; a
  low match rate means the two pipelines are not scoring the same thing and every later
  difference is confounded.
* Ranking change: do systems rank the same under the paper's single-judge G-Eval and
  objective metrics as under the new panel? Kendall's τ between every pair of columns.
"""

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
    """Per criterion: exact text-grade match rate and Spearman ρ (paper vs Eval-new).

    ``paper_scores`` is ``sample_id -> criterion -> score`` from the paper's G-Eval manifest.
    """
    ours: dict[str, dict[str, Mapping]] = {}
    for r in records:
        if r["kind"] == "pointwise" and r["judge_id"] == judge_id and r["system_id"] == system_id:
            ours.setdefault(r["criterion"], {})[r["sample_id"]] = r
    out: dict[str, dict] = {}
    for criterion, by_sample in ours.items():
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
        p, t, e = np.array(paper), np.array(text), np.array(expected)
        out[criterion] = {
            "n": int(p.size),
            "exact_match_rate": float(np.mean(p == t)),
            "mean_abs_diff_text": float(np.mean(np.abs(p - t))),
            "spearman_text": _safe(spearman_rho, p, t),
            "spearman_expected": _safe(spearman_rho, p, e),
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
