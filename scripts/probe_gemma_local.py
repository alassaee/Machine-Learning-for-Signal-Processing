"""Offline Gemma 4 E2B replication on the same frozen data. No API use or human ratings."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scripts.probe_duel_prompt import OPTIONS, encode_wav, local_server, response, sha256, variants
from scripts.replicate_duel_prompt import OUT, edits, followup, more_controls

FILES = {
    "gemma-4-E2B-it-Q4_0.gguf": "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52",
    "mmproj-gemma-4-E2B-it-Q8_0.gguf": "042cc2561806cd3b5cb5efb25cab76911e3100c43cc09d854904f921924b1429",
}


def make_parts(req, arm):
    if arm.startswith("direct_"):
        mode, base = arm.removeprefix("direct_").split("_", 1)
        if mode not in ("free", "fixed") or base not in ("original", "legend", "identical"):
            raise ValueError("Unexpected direct control")
        parts, options = make_parts(req, base)
        options["chat_template_kwargs"] = {"enable_thinking": False}
        if mode == "free":
            options.pop("grammar")
            options["max_tokens"] = 24
        return parts, options
    if arm in ("original", "legend", "identical"):
        text = req.prompt.text
        parts = [
            {"type": "input_audio", "input_audio": {"format": "wav", "data": encode_wav(c.path)}}
            for c in req.prompt.clips
        ]
        if arm == "legend":
            text = edits(text)
        if arm == "identical":
            parts[2] = parts[1]
        return parts + [{"type": "text", "text": text}], dict(OPTIONS)
    if arm == "neutral":
        return more_controls(req, arm)
    return variants(req.prompt, arm)


def main(args):
    plan, mapping, heldout, _, pilot, _ = followup()
    if sha256(args.server) != plan["server_sha256"]:
        raise ValueError("Server changed")
    files = [args.models / name for name in FILES]
    if any(sha256(p) != FILES[p.name] for p in files):
        raise ValueError("Model hash mismatch")
    jobs = [
        ("pilot", r, arm, "ab")
        for arm in ("original", "legend", "neutral", "free", "force_b", "force_t", "identical")
        for r in pilot
        if arm != "identical" or r.system_first
    ]
    extra = [
        ("repeat", r, arm, mapping[r.direction, r.sample_id])
        for r in heldout
        for arm in ("original", "legend")
    ]
    random.Random(2212).shuffle(extra)
    jobs += extra
    name = "gemma4"
    if args.direct:
        name = "gemma4_direct"
        jobs = [
            ("pilot", r, f"direct_{mode}_{arm}", "ab")
            for mode in ("free", "fixed")
            for arm in ("original", "legend", "identical")
            for r in pilot
            if arm != "identical" or r.system_first
        ]
        random.Random(2212).shuffle(jobs)
    if args.direct_repeat:
        name = "gemma4_direct_repeat"
        jobs = [
            ("repeat", r, f"direct_{mode}_{arm}", mapping[r.direction, r.sample_id])
            for mode in ("fixed", "free")
            for arm in ("original", "legend")
            for r in heldout
        ]
        random.Random(2212).shuffle(jobs)
    log = OUT / f"{name}.jsonl"
    completed = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["files"] != FILES or row["server"] != plan["server_sha256"]:
                raise ValueError("Incompatible saved results")
            completed[row["sha"], row["arm"]] = row
    counts = Counter()
    with (
        local_server(
            args.server,
            *files,
            judge_id="gemma4",
            family="gemma",
            device=plan["device"],
            log_path=OUT / f"{name}.log",
        ) as server,
        log.open("a", encoding="utf-8") as f,
    ):
        for i, (group, req, arm, labels) in enumerate(jobs, 1):
            key = req.prompt.sha256, arm
            parts, options = make_parts(req, arm)
            text = parts[-1]["text"]
            if key not in completed:
                # Compiling the kernels during the first audio request can take several minutes.
                result = response(server, parts, options, timeout=480)
                if "grammar" in options and result["raw"].strip() not in ("A", "B", "T"):
                    raise ValueError("No valid constrained letter")
                completed[key] = dict(
                    group=group,
                    sha=key[0],
                    arm=arm,
                    labels=labels,
                    files=FILES,
                    server=plan["server_sha256"],
                    options=options,
                    direction=req.direction,
                    contrast=req.system_id,
                    forward=req.system_first,
                    text=text,
                    **result,
                )
                print(json.dumps(completed[key]), file=f, flush=True)
            item = completed[key]
            if text != item["text"] or item["options"] != options:
                raise ValueError("Changed probe parameters")
            counts[group, arm, item["raw"].strip()[:10]] += 1
            if i == 1 or i % 12 == 0:
                print(i, len(jobs), group, arm, flush=True)
    if len(completed) != len(jobs):
        raise ValueError("Missing or duplicate requests")
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--server", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--direct", action="store_true", help="Pilot controls with enable_thinking explicitly set to false"
    )
    mode.add_argument(
        "--direct-repeat", action="store_true", help="Repeat direct controls on the same 24 scenes"
    )
    main(p.parse_args())
