"""Test the full project pairwise rubric separately from the letter-only probes."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.eval.judges.parsing import parse_pairwise
from cosynth.eval.judges.prompts import SpeechAudioLMPrompts
from scripts.probe_duel_prompt import PILOT, SOURCE, cases, encode_wav, local_server, response, sha256

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    plan = json.loads((SOURCE / "pilot/run.json").read_text(encoding="utf-8"))
    reqs, _ = cases(plan)
    if plan["server_sha256"] != sha256(args.server):
        raise ValueError("Changed llama server")
    source = SpeechAudioLMPrompts(Path(os.environ["SPEECHAUDIOLM_ROOT"]))
    out = PILOT / "prompt_probe"
    out.mkdir(exist_ok=True)
    targets = []
    for req in reqs:
        ctx, a, b = [c.path for c in req.prompt.clips]
        for same in [False, True] if req.system_first else [False]:
            prompt = source.pairwise(
                direction=req.direction,
                criterion=req.criterion,
                context=ctx,
                output_a=a,
                output_b=a if same else b,
            )
            if len(prompt.clips) != 3 or (prompt.clips[1].path == prompt.clips[2].path) != same:
                raise ValueError("Unexpected rubric audio inputs")
            targets.append((req, prompt, same))
    for key in args.judges:
        spec = plan["judges"][key]
        model, proj = [args.models / spec[k] for k in ("model", "projector")]
        if sha256(model) != spec["model_sha256"] or sha256(proj) != spec["projector_sha256"]:
            raise ValueError("Changed weights")
        counts = Counter()
        with (
            (out / f"{key}_rubric.jsonl").open("x", encoding="utf-8") as f,
            local_server(
                args.server,
                model,
                proj,
                judge_id=key,
                family=spec["family"],
                device=plan["device"],
                log_path=out / f"{key}_rubric.log",
            ) as server,
        ):
            for req, prompt, identical in targets:
                parts = [{"type": "text", "text": prompt.text}]
                for i, clip in enumerate(prompt.clips, 1):
                    parts.append({"type": "text", "text": f"Clip {i}:"})
                    parts.append(
                        {
                            "type": "input_audio",
                            "input_audio": {"format": "wav", "data": encode_wav(clip.path)},
                        }
                    )
                opts = {"max_tokens": 256, "temperature": 0.0, "seed": 42, "cache_prompt": False}
                result = response(server, parts, opts)
                parsed = parse_pairwise(result["raw"])
                choice = parsed.verdict.value if parsed.verdict is not None else "invalid"
                counts[identical, choice] += 1
                meta = dict(
                    arm="rubric",
                    direction=req.direction,
                    contrast=req.system_id,
                    forward=req.system_first,
                    identical=identical,
                    sha=req.prompt.sha256,
                    rubric_version=prompt.version,
                    text=prompt.text,
                    options=opts,
                    verdict=choice,
                    parse_status=parsed.status,
                )
                print(json.dumps({**meta, **result}), file=f, flush=True)
        print(key, counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--judges", nargs="+", default=["voxtral", "qwen25"], choices=["voxtral", "qwen25"])
    run(parser.parse_args())
