"""Local-only pointwise pilot. See docs/PILOTE_LOCAL.md for commands and caveats."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.eval.judges.llama_local import VERSION, LocalPrompts, grade_response, local_server
from cosynth.eval.judges.prompts import PAPER_CRITERIA, SpeechAudioLMPrompts
from cosynth.eval.judges.runner import build_requests, run_panel
from cosynth.eval.pipeline import load_systems, write_json

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "qwen25": ("qwen", "Qwen2.5-Omni-3B"),
    "voxtral": ("mistral", "Voxtral-Mini-3B-2507"),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shifted_references(refs):
    """Hold the output fixed, rotating input contexts by one position."""
    if len(refs) < 2 or len({ref.input_audio.resolve() for ref in refs}) != len(refs):
        raise ValueError("Need at least two distinct contexts")
    return [replace(item, input_audio=refs[(i + 1) % len(refs)].input_audio) for i, item in enumerate(refs)]


def prepare(root, out, direction, source, binary):
    manifests = {p.stem: p for p in sorted((root / direction).glob("*.jsonl"))}
    if not manifests:
        raise ValueError(f"No manifests in {root / direction}")
    data = load_systems(manifests, direction=direction, dataset_root=None)
    systems = data.systems
    studies = set()
    for name, path in manifests.items():
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()
        ]
        if len(rows) != len(systems[name]):
            raise ValueError("Expected the same complete sample set for every system")
        studies.update(row.get("study") for row in rows)
    if len(studies) != 1 or not all(studies):
        raise ValueError("Expected manifests from a single study")
    criteria = list(PAPER_CRITERIA[direction])
    prompts = LocalPrompts(source)
    requests, _ = build_requests(systems, prompts, criteria=criteria, pairwise=False)
    control, _ = build_requests(
        {"ground_truth": shifted_references(systems["ground_truth"])},
        prompts,
        criteria=["scenario_plausibility"],
        pairwise=False,
    )
    if any(len(r.prompt.clips) != 2 for r in control):
        raise ValueError("Context control needs two clips")
    paths = {clip.path for req in requests for clip in req.prompt.clips}
    plan = {
        "mode": "judges",
        "study": studies.pop(),
        "direction": direction,
        "criteria": criteria,
        "weights": source.criterion_weights(direction),
        "systems": {name: str(path.resolve()) for name, path in manifests.items()},
        "manifest_sha256": {name: sha256(path) for name, path in manifests.items()},
        "wav_sha256": {str(path.resolve()): sha256(path) for path in paths},
        "items_per_system": {name: len(items) for name, items in systems.items()},
        "pointwise_requests_per_judge": len(requests),
        "pairwise_requests_per_judge": 0,
        "control_requests_per_judge": len(control),
        "judges": {
            key: {
                "model": name + "-Q4_K_M.gguf",
                "projector": f"mmproj-{name}-Q8_0.gguf",
                "backend": "llama_local",
                "family": family,
            }
            for key, (family, name) in MODELS.items()
        },
        "prompt_source": {
            "speechaudiolm_commit": source.source.commit,
            "pointwise_prompt_version": VERSION,
            "original_version": source.pointwise_version,
        },
        "server_sha256": sha256(binary),
    }
    meta = out / "run.json"
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Incompatible experiment in {out}. Choose a new directory.")
    else:
        if (out / "judgments.jsonl").exists() or (out / "control.jsonl").exists():
            raise ValueError(f"Missing metadata for existing results in {out}")
        write_json(meta, plan)
    return plan, requests, control


def reuse_subset(previous, out, plan):
    """Extend the same experiment with new systems while preserving the original reports."""
    old = json.loads((previous / "run.json").read_text(encoding="utf-8"))
    if previous.resolve() == out.resolve():
        raise ValueError("Extending a run requires a distinct output folder")
    for key in (
        "mode",
        "direction",
        "study",
        "judges",
        "criteria",
        "weights",
        "server_sha256",
        "prompt_source",
        "control_requests_per_judge",
        "pairwise_requests_per_judge",
    ):
        if old[key] != plan[key]:
            raise ValueError(f"Incompatible run: {key}")
    for key in ("manifest_sha256", "wav_sha256", "items_per_system"):
        if not old[key].items() <= plan[key].items():
            raise ValueError(f"Changed pilot data: {key}")
    # run_panel also checks every row's judge model and prompt hash before reuse.
    for name in ("judgments.jsonl", "control.jsonl"):
        dest = out / name
        if not dest.exists():
            shutil.copyfile(previous / name, dest)


def run_set(judge, requests, path):
    start = time.monotonic()

    def progress(i, n):
        if judge.failures >= 3:
            raise RuntimeError(f"Three consecutive local errors, see {path}")
        if i in (1, 5, n) or i % 25 == 0:
            print(
                judge.judge_id,
                path.parent.name,
                path.name,
                f"{i}/{n}",
                round(time.monotonic() - start, 1),
                flush=True,
            )

    records = run_panel([judge], requests, output_path=path, progress=progress)
    own = [r for r in records if r["judge_id"] == judge.judge_id]
    errors = [r["error"] for r in own if r["status"] != "scored"]
    if len(own) != len(requests) or errors:
        raise RuntimeError(f"Incomplete results in {path}: {errors[:1]}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--server", required=True, type=Path)
    p.add_argument("--device", required=True, help="Device from llama-server --list-devices")
    p.add_argument("--only", choices=MODELS, help="Run one member of the two-judge plan")
    p.add_argument("--manifests", type=Path, default=ROOT / "outputs/listening_panel")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/local_pilot/audio_panel")
    p.add_argument("--directions", nargs="+", choices=["a2s", "s2a"], default=["s2a", "a2s"])
    p.add_argument("--probe", action="store_true", help="Test one pair, no ratings saved")
    p.add_argument("--reuse-from", type=Path, help="Previous panel to extend with additional systems")
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    prompts = SpeechAudioLMPrompts(load_config().eval.speechaudiolm_root)
    runs = {d: prepare(args.manifests, args.out / d, d, prompts, args.server) for d in args.directions}
    if len({v[0]["study"] for v in runs.values()}) != 1:
        p.error("Directions belong to different studies")
    if args.reuse_from:
        for direction, (plan, _, _) in runs.items():
            reuse_subset(args.reuse_from / direction, args.out / direction, plan)
    for key in [args.only] if args.only else MODELS:
        settings = next(iter(runs.values()))[0]["judges"][key]
        print("Starting", key, flush=True)
        with local_server(
            args.server,
            args.models / settings["model"],
            args.models / settings["projector"],
            judge_id=key,
            family=settings["family"],
            device=args.device,
            log_path=args.out / f"{key}.log",
        ) as judge:
            for direction, (_, requests, control) in runs.items():
                if args.probe:
                    for count in (1, 2):
                        prompt = next(r.prompt for r in requests if len(r.prompt.clips) == count)
                        choice = judge.infer(prompt)
                        print(direction, count, str(choice)[:900], flush=True)
                        print(grade_response(choice), flush=True)
                    continue
                run_set(judge, requests, args.out / direction / "judgments.jsonl")
                run_set(judge, control, args.out / direction / "control.jsonl")


if __name__ == "__main__":
    main()
