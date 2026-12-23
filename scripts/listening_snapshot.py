"""Aggregate complete listening grids without exporting participant IDs or individual votes."""

import hashlib
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.eval.listening import load_listening_test
from scripts.compare_humans import compare_humans, manifest_study, read_judgments, spearman_rho

ROOT = Path(__file__).resolve().parents[1]

PANEL = ROOT / "outputs/local_pilot/audio_panel"
NAMES = {
    "reference": "Référence TTAS",
    "flow": "Flow",
    "paper_cascade": "Cascade des auteurs",
    "paper_hierarchical": "Direct hiérarchique",
    "paper_flat": "Direct plat",
    "paper_direct": "Direct des auteurs",
}


DIRECTIONS = ("a2s", "s2a")
UNITS_PER_DIRECTION = 30


def complete_grids(rows, study, expected):
    latest = defaultdict(dict)
    for rating in rows:
        if rating.get("study") != study:
            continue
        unit = rating["direction"], rating["sample_id"], rating["system"]
        if unit not in expected:
            raise ValueError("Unrecognized task in current study")
        latest[rating["rater"]][unit] = rating
    grids = [grid for grid in latest.values() if grid.keys() == expected]
    return grids, len(latest) - len(grids)


def load_panel(test, direction):
    """The original study has six inputs and thirty outputs in each direction."""
    folder = PANEL / direction
    plan = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (
        manifest_study(plan) != test.study
        or plan["study"] != test.study
        or summary["synthetic"]
        or not summary["run_counts"]["initial"]["complete"]
    ):
        raise ValueError("Panel does not match")

    paths = {
        str(test.audio_file(direction, source, sample_id).resolve())
        for side, sample_id in test.tasks
        if side == direction
        for source in test.sources(direction)
    }
    if len(paths) != 36 or set(plan["wav_sha256"]) != paths:
        raise ValueError("Audio file list changed")
    for path, checksum in plan["wav_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != checksum:
            raise ValueError("Modified audio")

    records = read_judgments(folder / "judgments.jsonl")
    if len(records) != 300 or any(record["status"] != "scored" for record in records):
        raise ValueError("Incomplete panel")
    return records, summary["weights"]


def system_means(ratings, systems):
    means = {}
    for system in systems:
        votes = [rating for rating in ratings if rating["system"] == system]
        means[system] = {
            "overall": mean(vote["overall"] for vote in votes),
            **{key: mean(vote["scores"][key] for vote in votes) for key in votes[0]["scores"]},
        }
    return means


def compare_scenes(test, direction, grids):
    """Each scene contributes one win, tie or loss, regardless of listener count."""
    sample_ids = [sample_id for side, sample_id in test.tasks if side == direction]
    totals = {
        system: [
            sum(grid[direction, sample_id, system]["overall"] for grid in grids) for sample_id in sample_ids
        ]
        for system in test.systems(direction)
    }
    pairs = {}
    for first, second in combinations(totals, 2):
        differences = [a - b for a, b in zip(totals[first], totals[second])]
        pairs[f"{first}-{second}"] = [
            sum(value > 0 for value in differences),
            differences.count(0),
            sum(value < 0 for value in differences),
        ]
    return pairs


def listener_correlations(grids, keys):
    vectors = [[grid[key]["overall"] for key in keys] for grid in grids]
    # Spearman's coefficient is undefined for a constant set of ratings.
    ranked = [vector for vector in vectors if len(set(vector)) > 1]
    return [float(spearman_rho(first, second).coefficient) for first, second in combinations(ranked, 2)]


def summarize():
    test = load_listening_test(load_config("listening"))
    expected = {
        (direction, sample_id, system)
        for direction, sample_id in test.tasks
        for system in test.systems(direction)
    }
    if len(expected) != UNITS_PER_DIRECTION * len(DIRECTIONS):
        raise ValueError("Expected 60 units")
    grids, partial = complete_grids(test.read(), test.study, expected)
    if len(grids) < 2:
        raise ValueError("Need two complete sessions for agreement")

    results = {}
    for direction in DIRECTIONS:
        records, weights = load_panel(test, direction)
        ratings = [rating for grid in grids for (side, _, _), rating in grid.items() if side == direction]
        agreement = compare_humans(records, ratings, study=test.study, weights=weights)
        if (
            agreement["n_ratings"] != UNITS_PER_DIRECTION * len(grids)
            or agreement["overall"]["panel"]["n_units"] != UNITS_PER_DIRECTION
            or agreement["unmatched_panel_systems"]
            or agreement["unmatched_ratings_by_listening_system"]
        ):
            raise ValueError("Unmatched ratings")

        keys = sorted(key for key in expected if key[0] == direction)
        correlations = listener_correlations(grids, keys)
        results[direction] = {
            "agreement": agreement,
            "human_means": system_means(ratings, test.systems(direction)),
            "human_rho": mean(correlations) if correlations else None,
            "n_rho_pairs": len(correlations),
            "wins_ties_losses": compare_scenes(test, direction, grids),
        }
    return results, partial


def report(result, partial, prev):
    n = result["a2s"]["agreement"]["n_listeners"]
    lines = [
        f"# Écoute à l’aveugle · {n} parcours complets",
        "",
        f"Les {n} parcours couvrent les mêmes 60 extraits, soit {60 * n} évaluations. "
        f"Chaque direction comporte six scènes et cinq extraits par scène. Parcours partiels exclus du calcul — {partial}.",
        "",
        "Chaque ligne regroupe les notes de six extraits par personne. La note globale sur 100 est donnée directement. "
        "Les cinq critères utilisent une échelle de 1 à 5. L’écart compare la moyenne actuelle à celle des deux premiers parcours.",
    ]
    for d, block in result.items():
        names = dict(NAMES, ours="Notre système à huit candidats" if d == "a2s" else "Régression")
        lines.extend(
            [
                "",
                "## " + ("Ambiance vers parole" if d == "a2s" else "Parole vers ambiance"),
                "",
                "| Système | Global /100 | Écart | Modalité | Qualité | Plausibilité | Détail | "
                + ("Ton et débit" if d == "a2s" else "Adéquation acoustique")
                + " |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s, m in sorted(block["human_means"].items(), key=lambda x: -x[1]["overall"]):
            v = m["overall"]
            delta = v - prev[d]["human_means"][s]["overall"]
            scores = [
                m[k]
                for k in [
                    "target_modality",
                    "perceptual_quality",
                    "scenario_plausibility",
                    "controlled_detail",
                    "expressive_delivery" if d == "a2s" else "acoustic_fit",
                ]
            ]
            lines.append(
                (
                    f"| {names[s]} | {v:.2f} | {delta:+.2f} | "
                    + " | ".join(f"{x:.2f}" for x in scores)
                    + " |"
                ).replace(".", ",")
            )
        lines.extend(
            [
                "",
                "| Premier système | Second système | Premier devant | Égalité | Second devant |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for pair, values in block["wins_ties_losses"].items():
            a, b = pair.split("-")
            if {a, b} & {"ours", "flow"}:
                lines.append(f"| {names[a]} | {names[b]} | " + " | ".join(map(str, values)) + " |")
    lines.extend(
        [
            "",
            "## Accord sur la note globale",
            "",
            "Corrélations de rang de Spearman sur les 30 extraits de chaque direction, référence comprise. "
            "L’accord entre humains est la moyenne des corrélations par paire de personnes. "
            "Les scores automatiques individuels et ceux du panel sont comparés à la note moyenne humaine.",
            "",
            "| Sortie | Entre humains | Qwen | Voxtral | Panel | Panel à deux parcours |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for d, block in result.items():
        a = block["agreement"]["overall"]
        vals = [
            block["human_rho"],
            a["per_judge"]["qwen25"]["spearman"],
            a["per_judge"]["voxtral"]["spearman"],
            a["panel"]["spearman"],
            prev[d]["agreement"]["overall"]["panel"]["spearman"],
        ]
        lines.append(
            "| "
            + ("Parole" if d == "a2s" else "Ambiance")
            + " | "
            + " | ".join("—" if x is None else f"{x:.3f}".replace(".", ",") for x in vals)
            + " |"
        )
    lines.extend(
        [
            "",
            "Les juges ont donné des notes séparées par critère. Les duels A/B/T sont une expérience distincte. "
            "L’écoute utilise le sélecteur initial. Les six scènes ne suffisent pas pour établir un classement général.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    result, partial = summarize()
    prev = json.loads((PANEL / "completed_02/aggregate.json").read_text(encoding="utf-8"))
    if not all(result[d]["agreement"]["study"] == prev[d]["agreement"]["study"] for d in result):
        raise ValueError("Different listening study")
    text = report(result, partial, prev)
    print(text)
    out = PANEL / f"completed_{result['a2s']['agreement']['n_listeners']:02d}"
    if out.name != "completed_02":
        data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if out.exists() and (out / "aggregate.json").read_text(encoding="utf-8") != data:
            raise ValueError("Existing snapshot differs")
        out.mkdir(exist_ok=True)
        (out / "aggregate.json").write_text(data, encoding="utf-8")
        (out / "BILAN.md").write_text(text, encoding="utf-8")
