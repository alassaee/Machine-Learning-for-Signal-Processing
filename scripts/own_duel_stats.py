"""Order and letter diagnostics for paired comparisons of two internal outputs."""

from collections import defaultdict

from scripts.audit_duels import control_summary, decode, paired_summary
from scripts.pilot_local_duels import CRITERION, MODELS, TASKS


def _index(plan, rows, *, control):
    """Validate the latest attempt per request and keep raw letters in presentation order."""
    seen = set()
    valid = defaultdict(dict)
    failed = 0
    for row in rows:
        key = (row["direction"], row["sample_id"])
        judge, first = row["judge_id"], row["system_first"]
        entry = plan.get(key)
        if (
            entry is None
            or judge not in MODELS
            or type(first) is not bool
            or row["system_id"] != entry["contrast"]
            or (control and not entry["pilot"])
            or row.get("kind", "pairwise") != "pairwise"
            or row.get("criterion", CRITERION) != CRITERION
        ):
            raise ValueError("Unexpected judge, scene, contrast, order or criterion")
        request = judge, key, first
        if request in seen:
            raise ValueError("Duplicate judgment, use read_judgments before summarizing")
        seen.add(request)
        if row["status"] == "failed":
            failed += 1
            continue
        mapping = entry["labels"]
        valid[judge, key][first] = decode(row, mapping[::-1] if control else mapping)
    expected = 2 * len(MODELS) * sum(not control or e["pilot"] for e in plan.values())
    coverage = {
        "expected": expected,
        "scored": len(seen) - failed,
        "failed": failed,
        "missing": expected - len(seen),
    }
    pairs = {k: orders[True] + orders[False] for k, orders in valid.items() if len(orders) == 2}
    return pairs, coverage


def _summary(keys, pairs):
    tokens = [pairs[key] for key in keys if key in pairs]
    stats = (
        paired_summary(tokens)
        if tokens
        else {
            "n_scenes": 0,
            "letters": {},
            "patterns": {},
            "winner_changed": 0,
            "same_winner": 0,
            "one_tie": 0,
            "two_ties": 0,
        }
    )
    stats.update(n_expected=len(keys), n_pairs=len(tokens))
    stats["letters"] = {k: stats["letters"].get(k, 0) for k in "ABT"}
    stats["letter_rates"] = {
        k: n / (2 * len(tokens)) if tokens else None for k, n in stats["letters"].items()
    }
    stats["patterns"] = {a + b: stats["patterns"].get(a + b, 0) for a in "ABT" for b in "ABT"}
    return stats


def _by_judge(keys, plan, pairs, extra):
    def subset(field, value):
        return _summary([k for k in keys if plan[k][field] == value], pairs)

    # Compare identical audio orders, always interpreting the two mappings as AB then BA.
    ab, ba = {}, {}
    pilots = [k for k in keys if plan[k]["pilot"]]
    for k in pilots:
        if k in pairs and k in extra:
            ab[k], ba[k] = (pairs[k], extra[k]) if plan[k]["labels"] == "ab" else (extra[k], pairs[k])
    controls = (
        control_summary(ab, ba)
        if ab
        else {
            "n_scenes": 0,
            "n_comparisons": 0,
            "outcomes": {},
            "letters_with_labels_ba": {},
        }
    )
    controls["n_expected"] = len(pilots)
    return {
        "all": _summary(keys, pairs),
        "non_public": subset("public", False),
        "without_short_clips": _summary([k for k in keys if not plan[k].get("short", False)], pairs),
        "per_contrast": {c: subset("contrast", c) for c in sorted({plan[k]["contrast"] for k in keys})},
        "by_labels": {order: subset("labels", order) for order in ("ab", "ba")},
        "label_control": controls,
    }


def summarize_own(entries, rows, controls, *, require_complete=False):
    """Count complete two-order pairs per judge and direction. No identifiers are returned.

    Coverage counts individual calls. A scene contributes to letter controls only once
    both orders under both letter mappings have been scored by that judge.
    """
    plan = {}
    for entry in entries:
        key = entry["direction"], entry["sample_id"]
        if (
            key in plan
            or key[0] not in TASKS
            or not key[1]
            or not entry["contrast"]
            or entry["labels"] not in ("ab", "ba")
            or any(type(entry[k]) is not bool for k in ("public", "pilot"))
        ):
            raise ValueError("Invalid or duplicate scene in the plan")
        plan[key] = entry
    if not plan:
        raise ValueError("Empty plan")
    pairs, main = _index(plan, rows, control=False)
    extra, control = _index(plan, controls, control=True)
    complete = all(item["expected"] == item["scored"] for item in (main, control))
    if require_complete and not complete:
        raise ValueError(f"Incomplete internal duels: main={main}, controls={control}")
    directions = {}
    for d in sorted({k[0] for k in plan}):
        keys = [k for k in plan if k[0] == d]
        directions[d] = {}
        for judge in MODELS:
            regular = {k: pairs[judge, k] for k in keys if (judge, k) in pairs}
            flipped = {k: extra[judge, k] for k in keys if (judge, k) in extra}
            directions[d][judge] = _by_judge(keys, plan, regular, flipped)
    return {"complete": complete, "main": main, "controls": control, "directions": directions}


def markdown_report(summary, *, pilot=False):
    """One row per judge and direction. Main responses never include the extra controls."""
    title = "Contrôle sur 24 scènes" if pilot else "Duels entre nos sorties"
    state = "Terminé" if summary["complete"] else "Résultats provisoires"
    main, extra = summary["main"], summary["controls"]
    lines = [
        f"# {title}",
        "",
        f"**{state}** · {main['scored']} / {main['expected']} décisions principales "
        f"et {extra['scored']} / {extra['expected']} décisions de contrôle.",
        "",
        "Seules les entrées ayant reçu une réponse dans les deux ordres figurent dans ce tableau. "
        "A, B et T comptent les réponses brutes. Les quatre dernières colonnes comptent les paires. "
        "T indique une égalité.",
        "",
        "| Sortie | Juge | Paires | A | B | T | Gagnant différent | Même gagnant | Une égalité | Deux égalités |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    controls = [
        "",
        "## Quand seules les lettres changent",
        "",
        "Chaque comparaison garde les trois sons dans le même ordre et inverse les lettres des deux options. "
        "Chaque scène de contrôle fournit deux comparaisons par juge.",
        "",
        "| Sortie | Juge | Comparaisons | Même lettre, autre son | Autre lettre, même son | Une égalité | Deux égalités |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for direction, label in (("s2a", "Ambiance"), ("a2s", "Parole")):
        for key, result in summary["directions"].get(direction, {}).items():
            judge = {"qwen25": "Qwen2.5-Omni", "voxtral": "Voxtral Mini"}[key]
            p, c = result["all"], result["label_control"]
            letters, outcomes = p["letters"], c["outcomes"]
            prefix = f"| {label} | {judge} |"
            lines.append(
                f"{prefix} {p['n_pairs']} / {p['n_expected']} | {letters['A']} | {letters['B']} | "
                f"{letters['T']} | {p['winner_changed']} | {p['same_winner']} | "
                f"{p['one_tie']} | {p['two_ties']} |"
            )
            controls.append(
                f"{prefix} {c['n_comparisons']} | {outcomes.get('same_letter_switched_slot', 0)} | "
                f"{outcomes.get('same_slot_switched_letter', 0)} | {outcomes.get('one_tied', 0)} | "
                f"{outcomes.get('both_tied', 0)} |"
            )
    return "\n".join(
        lines
        + controls
        + [
            "",
            "Une lettre répétée après inversion des options désigne un autre extrait. "
            "Ces chiffres mesurent la cohérence des deux juges locaux sur la plausibilité. "
            "Ils ne suffisent pas à classer les générateurs.",
            "",
            "[Protocole](../../../docs/DUELS_INTERNES.md)",
            "",
        ]
    )
