"""Validate the matched prompt probes and report only aggregate results."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[1] / "outputs/local_pilot"
DATA = BASE / "prompt_probe"
ORIGINAL = "A for option A, B for option B, or T"
FLIPPED = "B for option B, A for option A, or T"
MODELS = {"voxtral": "Voxtral Mini 3B", "qwen25": "Qwen2.5-Omni 3B", "gemma4": "Gemma 4 E2B"}


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def letter(row):
    token = row["raw"].strip()
    if token not in ("A", "B", "T"):
        raise ValueError("Unexpected letter")
    return token


def check(first, second, size):
    if (
        len(first) != size
        or len(second) != size
        or {r["sha"] for r in first} != {r["sha"] for r in second}
        or len({r["sha"] for r in first}) != size
    ):
        raise ValueError("Incomplete matches")
    original = {r["sha"]: r for r in first}
    for r in second:
        base = original[r["sha"]]
        s = base["text"] if isinstance(base["text"], str) else base["text"][-1]
        t = r["text"] if isinstance(r["text"], str) else r["text"][-1]
        if (
            s.count(ORIGINAL) != 1
            or s.replace(ORIGINAL, FLIPPED) != t
            or base["options"] != r["options"]
            or any(r[k] != base[k] for k in ["direction", "contrast", "forward"])
        ):
            raise ValueError("Uncontrolled change")
    return original


def paired(first, second, size):
    original = check(first, second, size)
    changes = Counter((letter(original[r["sha"]]), letter(r)) for r in second)
    return {
        "n": size,
        "before": dict(Counter(letter(r) for r in first)),
        "after": dict(Counter(letter(r) for r in second)),
        "transitions": {a + b: n for (a, b), n in changes.items()},
        "changes": sum(n for (a, b), n in changes.items() if a != b),
        "flips": changes["A", "B"] + changes["B", "A"],
        "one_tie": sum(n for (a, b), n in changes.items() if (a == "T") != (b == "T")),
        "same_tie": changes["T", "T"],
    }


def order_check(rows, index):
    """Compare the SAME winner in the two file orders under fixed letter mappings."""
    scenes = defaultdict(dict)
    for r in rows:
        source = index[r["sha"]]
        key = (source["direction"], source["sample_id"])
        if (
            source["system_first"] != r["forward"]
            or source["direction"] != r["direction"]
            or source["system_id"] != r["contrast"]
            or r["forward"] in scenes[key]
        ):
            raise ValueError("Mismatched order or audio")
        scenes[key][r["forward"]] = (letter(r), r["labels"])
    counts = Counter()
    for pair in scenes.values():
        if set(pair) != {True, False} or pair[True][1] != pair[False][1]:
            raise ValueError("Need both audio orders with the same mapping")
        a, b = pair[True][0], pair[False][0]
        if "T" in (a, b):
            counts["two_ties" if a == b else "one_tie"] += 1
        else:
            counts["other_winner" if a == b else "same_winner"] += 1
    return {k: counts[k] for k in ("same_winner", "other_winner", "one_tie", "two_ties")}


def scene_changes(before, after, index):
    """Count each scene once, even when both presentations changed."""
    original = {r["sha"]: letter(r) for r in before}
    changed = Counter()
    for r in after:
        scene = index[r["sha"]]["sample_id"]
        changed[scene] += int(original[r["sha"]] != letter(r))
    if 2 * len(changed) != len(after):
        raise ValueError("Expected two presentations per distinct scene")
    counts = Counter(changed.values())
    return {"neither": counts[0], "one": counts[1], "both": counts[2]}


def relative_probs(row):
    p = defaultdict(float)
    for option in row["alternatives"]:
        if option["token"] in ("A", "B", "T"):
            p[option["token"]] += option["prob"]
    if set(p) != {"A", "B", "T"} or sum(p.values()) <= 0:
        raise ValueError("Grade probabilities missing")
    return {k: p[k] / sum(p.values()) for k in "ABT"}


def verify_common_inputs():
    """Rebuild the original request IDs from the archived text and ordered filenames."""
    controls = read(DATA / "gemma4.jsonl")
    for stage, group, n in [("pilot", "pilot", 12), ("rest", "repeat", 48)]:
        src = BASE / "duels_own" / stage
        plan = json.loads((src / "run.json").read_text(encoding="utf-8"))
        entries = {(e["direction"], e["sample_id"]): e for e in plan["entries"]}
        archive = {r["prompt_sha256"]: r for r in read(src / "duels.jsonl") if r["judge_id"] == "voxtral"}
        reference = [r for r in controls if r["group"] == group and r["arm"] == "original"]
        ids = {r["sha"] for r in reference}
        if len(ids) != n:
            raise ValueError("Missing original requests")
        for key in ("voxtral", "qwen25"):
            rows = read(DATA / (f"{key}.jsonl" if stage == "pilot" else f"{key}_repeat.jsonl"))
            if {r["sha"] for r in rows if r["arm"] == "legend"} != ids:
                raise ValueError("Different samples across models")
        for row in reference:
            old = archive[row["sha"]]
            e = entries[old["direction"], old["sample_id"]]
            a, b = e["left"], e["right"]
            if not old["system_first"]:
                a, b = b, a
            prompt = "\0".join([row["text"], "input_audio=" + e["context"], "output_a=" + a, "output_b=" + b])
            if (
                hashlib.sha256(prompt.encode()).hexdigest() != row["sha"]
                or row["labels"] != e["labels"]
                or row["options"] != plan["options"]
                or row["server"] != plan["server_sha256"]
            ):
                raise ValueError("Altered request, mapping, or server")


def direct_controls(*, repeat=False):
    """Check both decoding modes and keep empty or malformed replies out of the tie count."""
    stage = "repeat" if repeat else "pilot"
    rows = read(DATA / ("gemma4_direct_repeat.jsonl" if repeat else "gemma4_direct.jsonl"))
    base = {(r["arm"], r["sha"]): r for r in read(DATA / "gemma4.jsonl") if r["group"] == stage}
    if len(rows) != (192 if repeat else 60):
        raise ValueError("Incomplete direct controls")
    history = read(BASE / "duels_own" / ("rest" if repeat else "pilot") / "duels.jsonl")
    index = {r["prompt_sha256"]: r for r in history if r["judge_id"] == "voxtral" and r["status"] == "scored"}
    output = {}
    groups = {}
    arms = ["original", "legend"] if repeat else ["original", "legend", "identical"]
    for mode in ("free", "fixed"):
        for arm in arms:
            k = f"direct_{mode}_{arm}"
            trials = [r for r in rows if r["arm"] == k]
            if {r["sha"] for r in trials} != {h for a, h in base if a == arm}:
                raise ValueError("Different direct control sample")
            counts = Counter()
            for r in trials:
                old = base[arm, r["sha"]]
                opts = dict(old["options"], chat_template_kwargs={"enable_thinking": False})
                if mode == "free":
                    opts.pop("grammar")
                    opts["max_tokens"] = 24
                if opts != r["options"] or any(
                    r[f] != old[f]
                    for f in ("files", "server", "text", "labels", "direction", "contrast", "forward")
                ):
                    raise ValueError("Uncontrolled direct comparison")
                token = r["raw"].strip()
                counts[token if token in ("A", "B", "T") else "invalid"] += 1
            output[k] = dict(counts)
            groups[k] = trials
            if arm != "identical" and not counts["invalid"]:
                output[k + "_order"] = order_check(trials, index)
        left, right = (f"direct_{mode}_{arm}" for arm in ("original", "legend"))
        if not any("invalid" in output[k] for k in (left, right)):
            output[mode + "_legend_effect"] = paired(groups[left], groups[right], 48 if repeat else 12)
    for arm in arms:
        fixed = {r["sha"]: letter(r) for r in groups["direct_fixed_" + arm]}
        output[arm + "_matching_decoders"] = sum(
            r["raw"].strip() == fixed[r["sha"]] for r in groups["direct_free_" + arm]
        )
    return output


def summarize(key):
    original = read(DATA / f"{key}.jsonl")
    history = read(BASE / "duels_own/rest/duels.jsonl")
    index = {r["prompt_sha256"]: r for r in history if r["judge_id"] == "voxtral" and r["status"] == "scored"}
    if key == "gemma4":
        first = [r for r in original if r["group"] == "pilot"]
        rest = [r for r in original if r["group"] == "repeat"]
    else:
        if len(original) != 132 or any("error" in r for r in original):
            raise ValueError("Incomplete pilot or errors")
        other = read(DATA / f"{key}_repeat.jsonl")
        first = original + [r for r in other if r["arm"] != "legend"]
        rest = [r for r in other if r["arm"] == "legend"]
        earlier = {(r["judge_id"], r["prompt_sha256"]): r for r in history}
        for r in list(rest):
            old = earlier[key, r["sha"]]
            if (
                old["raw_responses"] != [r["baseline"]]
                or old["status"] != "scored"
                or old["system_first"] != r["forward"]
            ):
                raise ValueError("Original judgment changed")
            rest.append(dict(r, raw=r["baseline"], arm="original", text=r["text"].replace(FLIPPED, ORIGINAL)))
        if any(r["baseline"] != letter(r) for r in first if r["arm"] == "original"):
            raise ValueError("Pilot reproduction differs")
    arms = defaultdict(list)
    for r in first:
        arms[r["arm"]].append(r)
    for arm, rows in arms.items():
        if len(rows) != (6 if arm == "identical" else 12) or len({r["sha"] for r in rows}) != len(rows):
            raise ValueError("Duplicate or incomplete pilot")
    stats = {
        "pilot": paired(arms["original"], arms["legend"], 12),
        "tests": {
            arm: dict(Counter(r["raw"].strip() for r in rows))
            for arm, rows in arms.items()
            if arm != "scores"
        },
    }
    if "scores" in arms:
        weights = [relative_probs(r) for r in arms["scores"]]
        stats["mean_conditional"] = {k: mean(w[k] for w in weights) for k in "ABT"}
        stats["sampled"] = dict(Counter(letter(r) for r in arms["scores"]))
    for direction in ("s2a", "a2s", "all"):
        group = [r for r in rest if direction == "all" or r["direction"] == direction]
        before = [r for r in group if r["arm"] == "original"]
        after = [r for r in group if r["arm"] == "legend"]
        n = 48 if direction == "all" else 24
        if Counter(r["labels"] for r in after) != {"ab": n // 2, "ba": n // 2}:
            raise ValueError("Unbalanced mappings")
        stats[direction] = paired(before, after, n)
        stats[direction]["order_original"] = order_check(before, index)
        stats[direction]["order_reversed_legend"] = order_check(after, index)
        stats[direction]["changed_by_scene"] = scene_changes(before, after, index)
    if key != "gemma4":
        rubric = read(DATA / f"{key}_rubric.jsonl")
        if len(rubric) != 18:
            raise ValueError("Incomplete rubric")
        stats["rubric"] = {
            k: dict(Counter(r["verdict"] for r in rubric if r["identical"] == identical))
            for k, identical in [("distinct", False), ("identical", True)]
        }
        stats["length_stops"] = sum(r["finish"] == "length" for r in rubric)
    return stats


if __name__ == "__main__":
    verify_common_inputs()
    result = {k: summarize(k) for k in MODELS}
    if (DATA / "gemma4_direct.jsonl").exists():
        result["gemma4"]["direct"] = direct_controls()
    if (DATA / "gemma4_direct_repeat.jsonl").exists():
        result["gemma4"]["direct_repeat"] = direct_controls(repeat=True)
    report = json.dumps(result, indent=2, ensure_ascii=False)
    (DATA / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
