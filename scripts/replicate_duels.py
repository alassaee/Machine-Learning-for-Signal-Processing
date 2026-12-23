"""Replicate the local plausibility duel on the 100 public scenes per direction.

One prespecified system per scene, each balanced over 25 scenes. All pairs run
twice, reversing the two WAVs. On five new scenes per system also switch the
letter assignments, keeping the explanation, grammar and audio order fixed.
No human data are used. Results go into a separate directory.
"""

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.eval.io.manifest import EvalItem
from cosynth.eval.judges.llama_local import local_server
from cosynth.eval.judges.protocol import SCORED
from cosynth.eval.judges.runner import run_panel
from cosynth.eval.listening import load_listening_test
from scripts.pilot_local_duels import (
    CRITERION,
    MODELS,
    OPTIONS,
    TASKS,
    VERDICTS,
    DuelJudge,
    check_run,
    requests_for,
    sha256,
)

ROOT = Path(__file__).resolve().parents[1]

SEED = 7030
PILOT = ROOT / "outputs/local_pilot"


def allocate(ids, systems, original, seed):
    """Random allocation fixed without reference to either model's verdicts."""
    keys = sorted(ids)
    names = sorted(systems)
    if len(keys) != 100 or len(set(keys)) != 100 or len(names) != 4 or len(set(names)) != 4:
        raise ValueError("Expected 100 unique public scenes and four systems")
    if len(original) != 12 or len(set(original)) != 12 or not set(original) <= set(keys):
        raise ValueError("Original scenes missing")
    rng = random.Random(seed)
    rng.shuffle(keys)
    allocated = {name: keys[i::4] for i, name in enumerate(names)}
    extra = {
        name: rng.sample([i for i in group if i not in original], 5) for name, group in allocated.items()
    }
    return allocated, extra


def reverse_labels(request):
    original = "Clip 2 is option A. Clip 3 is option B."
    if request.prompt.text.count(original) != 1:
        raise ValueError("Changed baseline instructions")
    text = request.prompt.text.replace(original, "Clip 2 is option B. Clip 3 is option A.")
    return replace(
        request, prompt=replace(request.prompt, text=text, version=request.prompt.version + "_labels_ba")
    )


class ReversedJudge(DuelJudge):
    def compare(self, request):
        result = super().compare(request)
        letter = result.raw_response.translate(str.maketrans("AB", "BA"))
        return replace(result, verdict=VERDICTS[letter])


def check_swap(requests):
    groups = {}
    for r in requests:
        key = (r.direction, r.sample_id)
        if r.system_first in groups.setdefault(key, {}):
            raise ValueError("Repeated scene in this direction")
        groups[key][r.system_first] = r
    for orders in groups.values():
        if set(orders) != {False, True}:
            raise ValueError("Missing order in this direction")
        a, b = orders[True], orders[False]
        x, y = a.prompt, b.prompt
        if (
            x.text != y.text
            or a.system_id != b.system_id
            or x.clips[0] != y.clips[0]
            or x.clips[1].path != y.clips[2].path
            or x.clips[2].path != y.clips[1].path
            or x.clips[1].path == x.clips[2].path
        ):
            raise ValueError("Not a matched order reversal")


def design():
    study = load_listening_test(load_config("listening"))
    if study.missing_files():
        raise FileNotFoundError("Public clips are missing")
    old = {d: sorted(sid for task, sid in study.tasks if d == task) for d in TASKS}
    original = set(sum(old.values(), []))
    baseline, flipped, plan = [], [], {}
    for n, d in enumerate(TASKS):
        paths = study.sources(d)
        allocation, extra = allocate(study.ids, set(paths) - {"input", "reference"}, original, SEED + n)
        groups = {
            s: [
                EvalItem(
                    sid,
                    s,
                    d,
                    paths["input"] / f"{sid}.wav",
                    paths[s] / f"{sid}.wav",
                    paths["reference"] / f"{sid}.wav",
                )
                for sid in keys
            ]
            for s, keys in allocation.items()
        }
        requests = requests_for(groups, d)
        baseline.extend(requests)
        flipped.extend(reverse_labels(r) for r in requests if r.sample_id in extra[r.system_id])
        plan[d] = {"systems": allocation, "swapped_labels": extra, "original": old[d]}
    for group in (baseline, flipped):
        random.Random(SEED).shuffle(group)
        check_swap(group)
    if len(baseline) != 400 or len(flipped) != 80:
        raise ValueError("Incomplete design")
    files = {c.path.resolve() for r in baseline for c in r.prompt.clips}
    hashes = {str(path): sha256(path) for path in sorted(files)}
    for r in baseline:
        a, b = (hashes[str(c.path.resolve())] for c in r.prompt.clips[1:])
        if a == b:
            raise ValueError("Identical audio in a regular duel")
    return {"ab": baseline, "ba": flipped}, {
        "study": study.study,
        "seed": SEED,
        "design": plan,
        "wav_sha256": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", type=Path, default=PILOT / "duels_public")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    batches, info = design()
    initial = json.loads((PILOT / "duels/run.json").read_text(encoding="utf-8"))
    if (
        initial["study"] != info["study"]
        or initial["options"] != OPTIONS
        or initial["server_sha256"] != sha256(args.server)
        or initial["device"] != args.device
    ):
        raise ValueError("Expected the original study, server, device and decoding")
    judges = initial["judges"]
    if set(judges) != set(MODELS):
        raise ValueError("Different judge set")
    for spec in judges.values():
        for field in ("model", "projector"):
            if sha256(args.models / spec[field]) != spec[field + "_sha256"]:
                raise ValueError("Different weights from the first run")
    plans = {}
    for condition, requests in batches.items():
        plans[condition] = dict(
            info,
            judges=judges,
            criterion=CRITERION,
            options=OPTIONS,
            server_sha256=initial["server_sha256"],
            device=args.device,
            condition=condition,
            ordered_prompt_hashes=[r.prompt.sha256 for r in requests],
        )
        print(condition, len(requests), "calls per judge", flush=True)
        if not args.dry_run:
            check_run(args.out / condition, plans[condition], requests)
    if args.dry_run:
        return
    for key in MODELS:
        spec = judges[key]
        with local_server(
            args.server,
            args.models / spec["model"],
            args.models / spec["projector"],
            judge_id=key,
            family=spec["family"],
            device=args.device,
            log_path=args.out / f"{key}.log",
        ) as server:
            for condition, requests in batches.items():
                judge = (DuelJudge if condition == "ab" else ReversedJudge)(server)
                path = args.out / condition / "duels.jsonl"

                def progress(i, n):
                    if judge.failures >= 3:
                        raise RuntimeError(f"Three consecutive errors, inspect {path}")
                    if i in (1, n) or i % 40 == 0:
                        print(key, condition, f"{i}/{n}", flush=True)

                run_panel([judge], [], requests, output_path=path, progress=progress)
                rows = check_run(path.parent, plans[condition], requests)
                if sum(r["judge_id"] == key and r["status"] == SCORED for r in rows) != len(requests):
                    raise RuntimeError("Incomplete block, rerun to retry")
    print("Completed both judges and both mappings", flush=True)


if __name__ == "__main__":
    main()
