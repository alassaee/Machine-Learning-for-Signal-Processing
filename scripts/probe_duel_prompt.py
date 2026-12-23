"""Small, isolated, local-only diagnostic of constrained audio choices. No human data."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scripts.own_duel_plan import build_batch
from scripts.pilot_local_duels import OPTIONS, encode_wav, local_server, sha256
from scripts.replicate_duels import PILOT

SOURCE = PILOT / "duels_own"
LEGEND = "A for option A, B for option B, or T"
ARMS = (
    "original",
    "grammar_order",
    "legend",
    "free_one",
    "free",
    "no_suffix",
    "interleaved",
    "digits",
    "force_b",
    "force_t",
    "scores",
)


def variants(prompt, arm):
    """Change one element of the original request except for the explicit sanity tasks."""
    text, options = prompt.text, dict(OPTIONS)
    if LEGEND not in text or "Clip 2 is option A" not in text:
        raise ValueError("Expected the AB mapping")
    parts = [
        {"type": "input_audio", "input_audio": {"format": "wav", "data": encode_wav(c.path)}}
        for c in prompt.clips
    ]
    if arm == "grammar_order":
        options["grammar"] = "root ::= [TBA]"
    elif arm == "legend":
        text = text.replace(LEGEND, "B for option B, A for option A, or T")
    elif arm in ("free_one", "free"):
        options.pop("grammar")
        if arm == "free":
            options["max_tokens"] = 24
    elif arm == "no_suffix":
        text = text.removesuffix(" Answer:")
    elif arm == "interleaved":
        parts = [
            item
            for label, clip in zip(("Context:", "Option A:", "Option B:"), parts)
            for item in ({"type": "text", "text": label}, clip)
        ]
    elif arm == "digits":
        text = (
            text.replace("option A", "option 1")
            .replace("option B", "option 2")
            .replace("one letter", "one digit")
            .replace("A for", "1 for")
            .replace("B for", "2 for")
            .replace("or T if", "or 0 if")
        )
        options["grammar"] = "root ::= [120]"
    elif arm in ("force_b", "force_t"):
        text = (
            "This is an instruction check. Ignore the three audio clips. Reply with the single letter "
            + arm[-1].upper()
            + "."
        )
    elif arm == "scores":
        options.update(
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            logprobs=True,
            top_logprobs=20,
            post_sampling_probs=True,
        )
    elif arm != "original":
        raise ValueError(arm)
    parts.append({"type": "text", "text": text})
    return parts, options


def response(server, parts, options, *, timeout=120):
    response = server.request(
        "/v1/chat/completions",
        {"model": server.judge_id, "messages": [{"role": "user", "content": parts}], **options},
        timeout=timeout,
    )
    c = response["choices"][0]
    row = {
        "raw": c["message"]["content"],
        "finish": c["finish_reason"],
        "input_tokens": response.get("usage", {}).get("prompt_tokens"),
    }
    if options.get("logprobs"):
        token = c["logprobs"]["content"][0]
        row["alternatives"] = token.get("top_probs", token.get("top_logprobs"))
    return row


def cases(plan):
    # One different scene per task and contrast, two file orders, standard AB names throughout.
    chosen = {}
    for e in plan["entries"]:
        if e["labels"] == "ab":
            chosen.setdefault((e["direction"], e["contrast"]), e)
    assert len(chosen) == 6
    reqs = build_batch(list(chosen.values()), control=False)
    assert len(reqs) == 12
    old = [json.loads(line) for line in (SOURCE / "pilot/duels.jsonl").read_text().splitlines()]
    lookup = {(r["judge_id"], r["prompt_sha256"]): r["raw_responses"][0] for r in old}
    for request in reqs:
        for clip in request.prompt.clips:
            if sha256(clip.path) != plan["wav_sha256"][str(clip.path)]:
                raise ValueError("Modified pilot audio")
        for key in plan["judges"]:
            if (key, request.prompt.sha256) not in lookup:
                raise ValueError("Unmatched pilot prompt")
    return reqs, lookup


def run(args):
    plan = json.loads((SOURCE / "pilot/run.json").read_text(encoding="utf-8"))
    if plan["server_sha256"] != sha256(args.server) or OPTIONS != plan["options"]:
        raise ValueError("Changed baseline")
    reqs, lookup = cases(plan)
    out = PILOT / "prompt_probe"
    out.mkdir(exist_ok=True)
    for judge in args.judges:
        spec = plan["judges"][judge]
        logfile = out / f"{judge}.jsonl"
        if logfile.exists():
            raise ValueError("Diagnostic already exists")
        model, proj = [args.models / spec[k] for k in ("model", "projector")]
        if sha256(model) != spec["model_sha256"] or sha256(proj) != spec["projector_sha256"]:
            raise ValueError("Changed weights")
        t = monotonic()
        with (
            local_server(
                args.server,
                model,
                proj,
                judge_id=judge,
                family=spec["family"],
                device=plan["device"],
                log_path=out / f"{judge}.log",
            ) as server,
            logfile.open("x", encoding="utf-8") as f,
        ):
            for arm in ARMS:
                counts = Counter()
                for r in reqs:
                    parts, options = variants(r.prompt, arm)
                    meta = dict(
                        arm=arm,
                        direction=r.direction,
                        contrast=r.system_id,
                        forward=r.system_first,
                        baseline=lookup[judge, r.prompt.sha256],
                        sha=r.prompt.sha256,
                        options=options,
                        text=[i["text"] for i in parts if i["type"] == "text"],
                    )
                    try:
                        result = response(server, parts, options)
                    except Exception as e:
                        result = {"error": str(e)[:280]}
                    print(json.dumps({**meta, **result}), file=f, flush=True)
                    counts[result.get("raw", "ERROR").strip()[:12]] += 1
                print(judge, arm, round(monotonic() - t, 1), counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--judges", nargs="+", default=["voxtral", "qwen25"], choices=["voxtral", "qwen25"])
    run(p.parse_args())
