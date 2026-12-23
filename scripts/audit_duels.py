"""Check both presentations of every public duel, including reversed letter controls."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosynth.eval.judges.runner import read_judgments
from cosynth.eval.pipeline import write_json
from scripts.pilot_local_duels import MODELS, OPTIONS, TASKS, VERDICTS, check_run
from scripts.replicate_duels import PILOT, design


def decode(row, mapping):
    if row["status"] != "scored" or row.get("error") or len(row["raw_responses"]) != 1:
        raise ValueError("Failed or invalid judgment")
    token = row["raw_responses"][0]
    if token not in VERDICTS or mapping not in ("ab", "ba"):
        raise ValueError("Unexpected response or mapping")
    expected = VERDICTS[token if mapping == "ab" else {"A": "B", "B": "A", "T": "T"}[token]]
    if row["verdict"] != expected:
        raise ValueError("Letter and decoded slot do not agree")
    return token


def paired_summary(tokens):
    # One string per scene. First response with the system first, then with it second.
    if not tokens or any(len(t) != 2 or set(t) - set("ABT") for t in tokens):
        raise ValueError("Incomplete pair")
    counts = Counter(tokens)
    by_letter = Counter("".join(tokens))
    win_flips = counts["AA"] + counts["BB"]
    stable = counts["AB"] + counts["BA"]
    return {
        "n_scenes": len(tokens),
        "letters": dict(by_letter),
        "winner_changed": win_flips,
        "same_winner": stable,
        "two_ties": counts["TT"],
        "one_tie": len(tokens) - win_flips - stable - counts["TT"],
        "patterns": dict(sorted(counts.items())),
    }


def control_summary(standard, reversed_labels):
    if not standard or set(standard) != set(reversed_labels):
        raise ValueError("Mismatched label controls")
    outcomes = Counter()
    for key, pair in standard.items():
        if (
            len(pair) != 2
            or len(reversed_labels[key]) != 2
            or (set(pair) | set(reversed_labels[key])) - set("ABT")
        ):
            raise ValueError("Incomplete label control")
        for a, b in zip(pair, reversed_labels[key]):
            if a == b == "T":
                outcomes["both_tied"] += 1
            elif "T" in (a, b):
                outcomes["one_tied"] += 1
            elif a == b:
                outcomes["same_letter_switched_slot"] += 1
            else:
                outcomes["same_slot_switched_letter"] += 1
    return {
        "n_scenes": len(standard),
        "n_comparisons": sum(outcomes.values()),
        "outcomes": dict(outcomes),
        "letters_with_labels_ba": dict(Counter("".join(reversed_labels.values()))),
    }


def analyze(folder):
    requests, info = design()
    old = json.loads((PILOT / "duels/run.json").read_text(encoding="utf-8"))
    pilot = {
        (r["judge_id"], r["direction"], r["sample_id"], r["system_id"], r["system_first"]): r
        for r in read_judgments(PILOT / "duels/duels.jsonl")
    }
    outputs = {}
    for condition, batch in requests.items():
        root = folder / condition
        plan = json.loads((root / "run.json").read_text(encoding="utf-8"))
        if (
            any(plan[k] != value for k, value in info.items())
            or plan["condition"] != condition
            or plan["options"] != OPTIONS
            or any(
                plan[k] != old[k]
                for k in ("judges", "device", "server_sha256", "criterion", "study", "options")
            )
            or plan["ordered_prompt_hashes"] != [r.prompt.sha256 for r in batch]
        ):
            raise ValueError("Different prompts, inputs or model settings")
        rows = check_run(root, plan, batch)
        if len(rows) != len(batch) * len(MODELS):
            raise ValueError("Missing cases")
        for row in rows:
            key = (row["judge_id"], row["direction"], row["sample_id"], row["system_id"], row["system_first"])
            letter = decode(row, condition)
            outcomes = outputs.setdefault(key, {})
            outcomes[condition] = letter
            if condition == "ab" and key in pilot:
                if row["prompt_sha256"] != pilot[key]["prompt_sha256"]:
                    raise ValueError("Different pilot prompt")
                outcomes["original"] = decode(pilot[key], "ab")
    results, records = {}, []
    original = set().union(*(d["original"] for d in info["design"].values()))
    for d in TASKS:
        plan = info["design"][d]
        systems = {k: sys_name for sys_name, keys in plan["systems"].items() for k in keys}
        controls = set().union(*plan["swapped_labels"].values())
        if len(controls) != 20 or controls & original or len(systems) != 100:
            raise ValueError("Control leakage or missing data")
        results[d] = {}
        for judge in MODELS:
            regular, reverse = {}, {}
            repeats, matches = 0, 0
            for i, k in enumerate(sorted(systems), 1):
                pair = [outputs[(judge, d, k, systems[k], order)] for order in (True, False)]
                regular[k] = "".join(row["ab"] for row in pair)
                if k in controls:
                    reverse[k] = "".join(row["ba"] for row in pair)
                if k in plan["original"]:
                    repeats += 2
                    matches += sum(row["original"] == row["ab"] for row in pair)
                records.append(
                    {
                        "scene": i,
                        "sample_id": k,
                        "direction": d,
                        "judge": judge,
                        "system": systems[k],
                        "in_original_direction": k in plan["original"],
                        "new_in_both": k not in original,
                        "system_first": regular[k][0],
                        "reference_first": regular[k][1],
                        "labels_ba_system_first": reverse[k][0] if k in controls else "",
                        "labels_ba_reference_first": reverse[k][1] if k in controls else "",
                    }
                )
            results[d][judge] = {
                "all_public": paired_summary(list(regular.values())),
                "new_in_direction": paired_summary(
                    [r for k, r in regular.items() if k not in plan["original"]]
                ),
                "new_in_both": paired_summary([r for k, r in regular.items() if k not in original]),
                "per_system": {
                    s: paired_summary([regular[k] for k in keys]) for s, keys in plan["systems"].items()
                },
                "label_control": control_summary({k: regular[k] for k in reverse}, reverse),
                "repeated_pilot_calls": repeats,
                "repeated_pilot_matches": matches,
            }
    return results, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PILOT / "duels_public")
    args = parser.parse_args()
    results, records = analyze(args.out)
    write_json(args.out / "summary.json", results)
    with (args.out / "paired.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for d in TASKS:
        for j in MODELS:
            block = results[d][j]
            print(d, j, block["all_public"], block["label_control"])


if __name__ == "__main__":
    main()
