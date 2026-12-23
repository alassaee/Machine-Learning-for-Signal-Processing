"""Paired follow-up on new prompts. Identical waves, counterbalanced label mappings."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scripts.pilot_local_duels import encode_wav
from scripts.probe_duel_prompt import (
    LEGEND,
    OPTIONS,
    PILOT,
    SOURCE,
    build_batch,
    cases,
    local_server,
    response,
    sha256,
    variants,
)

OUT = PILOT / "prompt_probe"


def select(plan, excluded):
    """Two fresh scenes per task, contrast and label assignment, chosen without reading votes."""
    pool = sorted(plan["entries"], key=lambda e: (e["direction"], e["sample_id"]))
    random.Random(2212).shuffle(pool)
    counts = Counter()
    chosen = []
    used = set(excluded)
    for e in pool:
        key = e["direction"], e["contrast"], e["labels"]
        if e["pilot"] or e["public"] or e["sample_id"] in used or counts[key] == 2:
            continue
        counts[key] += 1
        used.add(e["sample_id"])
        chosen.append(e)
    if len(counts) != 12 or set(counts.values()) != {2}:
        raise ValueError("Unbalanced secondary sample")
    return chosen


def edits(text):
    if text.count(LEGEND) != 1:
        raise ValueError("Original legend missing")
    return text.replace(LEGEND, "B for option B, A for option A, or T")


def followup():
    plan = json.loads((SOURCE / "rest/run.json").read_text(encoding="utf-8"))
    pilot = json.loads((SOURCE / "pilot/run.json").read_text(encoding="utf-8"))
    if (
        any(pilot[k] != plan[k] for k in ("judges", "device", "server_sha256", "options"))
        or plan["options"] != OPTIONS
    ):
        raise ValueError("Changed protocol")
    chosen = select(plan, {e["sample_id"] for e in pilot["entries"]})
    mapping = {(e["direction"], e["sample_id"]): e["labels"] for e in chosen}
    work = build_batch(chosen, control=False)
    for p in {clip.path for req in work for clip in req.prompt.clips}:
        if sha256(p) != plan["wav_sha256"][str(p)]:
            raise ValueError("Wave changed")
    old = [json.loads(line) for line in (SOURCE / "rest/duels.jsonl").read_text().splitlines()]
    lookup = {
        (r["judge_id"], r["prompt_sha256"]): r["raw_responses"][0] for r in old if r["status"] == "scored"
    }
    pilot_requests, pilot_responses = cases(pilot)
    return plan, mapping, work, lookup, pilot_requests, pilot_responses


def more_controls(req, arm):
    parts, options = variants(req.prompt, "original")
    start, suffix = req.prompt.text.split("Answer with exactly one letter: ")
    tie = "T if equally plausible (including identical clips) or equally implausible"
    if arm == "neutral":
        parts[-1]["text"] = start + "Reply with the winning option's letter. Use " + tie + "."
    elif arm == "tie_first":
        parts[-1]["text"] = (
            start + "Answer with exactly one letter: " + tie + ", A for option A, or B for option B. Answer:"
        )
    else:
        raise ValueError(arm)
    return parts, options


def run(args):
    plan, mapping, work, lookup, pilot, baseline = followup()
    if sha256(args.server) != plan["server_sha256"]:
        raise ValueError("Changed local server")
    for key in args.judges:
        spec = plan["judges"][key]
        model, proj = [args.models / spec[k] for k in ("model", "projector")]
        if sha256(model) != spec["model_sha256"] or sha256(proj) != spec["projector_sha256"]:
            raise ValueError("Changed model")
        with (
            (OUT / f"{key}_repeat.jsonl").open("x", encoding="utf-8") as f,
            local_server(
                args.server,
                model,
                proj,
                judge_id=key,
                family=spec["family"],
                device=plan["device"],
                log_path=OUT / f"{key}_repeat.log",
            ) as server,
        ):
            for arm in ["legend", "neutral", "tie_first"]:
                counts = Counter()
                for req in work if arm == "legend" else pilot:
                    h = req.prompt.sha256
                    if arm == "legend":
                        parts = [
                            {
                                "type": "input_audio",
                                "input_audio": {"format": "wav", "data": encode_wav(clip.path)},
                            }
                            for clip in req.prompt.clips
                        ]
                        parts.append({"type": "text", "text": edits(req.prompt.text)})
                        options = dict(OPTIONS)
                        ab = mapping[req.direction, req.sample_id]
                        old = lookup[key, h]
                    else:
                        parts, options = more_controls(req, arm)
                        ab = "ab"
                        old = baseline[key, h]
                    result = response(server, parts, options)
                    answer = result["raw"].strip()
                    if answer not in ("A", "B", "T"):
                        raise ValueError("Unexpected letter")
                    counts[(old, answer)] += 1
                    meta = dict(
                        arm=arm,
                        baseline=old,
                        sha=h,
                        labels=ab,
                        direction=req.direction,
                        contrast=req.system_id,
                        forward=req.system_first,
                        text=parts[-1]["text"],
                        options=options,
                    )
                    print(json.dumps({**meta, **result}), file=f, flush=True)
                print(key, arm, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--judges", nargs="+", default=["voxtral", "qwen25"], choices=["voxtral", "qwen25"])
    run(p.parse_args())
