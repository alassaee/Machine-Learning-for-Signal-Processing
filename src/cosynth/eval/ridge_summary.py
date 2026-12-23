"""Paired listening results for the original and Ridge selections."""

from collections import defaultdict
from statistics import fmean


def summarize_ridge(test) -> dict:
    """Summarize complete listeners only. Each shared WAV has exactly one raw vote.

    Within a system, n includes shared votes and shared is the subset borrowed
    from the canonical system. Only ratings counts physical listening responses.
    The comparison unit is a scene, averaged over all complete listeners.
    """
    samples = defaultdict(list)
    source = {}
    for direction, sample in test.tasks:
        samples[direction].append(sample)
        aliases = test.aliases.get((direction, sample), {})
        systems = test.systems(direction)
        if not aliases.keys() <= set(systems) or not set(aliases.values()) <= set(systems) - aliases.keys():
            raise ValueError("Each shared WAV must refer to a directly rated system.")
        for system in systems:
            source[direction, sample, system] = direction, sample, aliases.get(system, system)

    expected = set(source.values())
    grids = defaultdict(dict)
    for row in test.read():
        if row.get("study") != test.study:
            continue
        unit = row["direction"], row["sample_id"], row["system"]
        if unit not in expected:
            raise ValueError("Unexpected rating for this listening study.")
        # The append-only log can contain a correction for an earlier vote.
        grids[row["rater"]][unit] = row
    complete = [grid for grid in grids.values() if grid.keys() == expected]

    summaries = {}
    for direction, ids in samples.items():
        summaries[direction] = {}
        for system in test.systems(direction):
            keys = [source[direction, sample, system] for sample in ids]
            rows = [grid[key] for grid in complete for key in keys]
            summaries[direction][system] = {
                "n": len(rows),
                "shared": len(complete) * sum(owner != system for _, _, owner in keys),
                "overall": fmean(row["overall"] for row in rows) if rows else None,
                "scores": {
                    criterion: fmean(row["scores"][criterion] for row in rows)
                    for criterion in rows[0]["scores"]
                }
                if rows
                else {},
            }

    comparisons = []
    for baseline, ridge in (("ours", "regression_selector"), ("flow", "flow_selector")):
        pairs = [(source["s2a", sample, baseline], source["s2a", sample, ridge]) for sample in samples["s2a"]]
        changed = [(a, b) for a, b in pairs if a != b]
        # Use integer sums to avoid rounding a close preference into a tie.
        diffs = (
            [sum(grid[b]["overall"] - grid[a]["overall"] for grid in complete) for a, b in changed]
            if complete
            else []
        )
        comparisons.append(
            {
                "baseline": baseline,
                "ridge": ridge,
                "scenes": len(pairs),
                "changed": len(changed),
                "delta": sum(diffs) / (len(pairs) * len(complete)) if pairs and complete else None,
                "changed_delta": fmean(diffs) / len(complete) if diffs else None,
                "wins": sum(d > 0 for d in diffs),
                "ties": diffs.count(0),
                "losses": sum(d < 0 for d in diffs),
            }
        )
    return {
        "complete": len(complete),
        "partial": len(grids) - len(complete),
        "ratings": len(complete) * len(expected),
        "per_listener": len(expected),
        "systems": summaries,
        "comparisons": comparisons,
    }
