"""Blind local plausibility duels on the 12 scenes of the existing audio pilot.

Use the --models, --server and --device arguments of run_local_audio_panel.py.
--dry-run checks inputs without starting llama.cpp. Rerun to retry failures.
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM
from cosynth.eval.judges.llama_local import encode_wav, local_server
from cosynth.eval.judges.protocol import SCORED, AudioClip, PairwiseRequest, PairwiseResult, RenderedPrompt
from cosynth.eval.judges.runner import read_judgments, run_panel
from cosynth.eval.judges.summary import summarize_panel
from cosynth.eval.pipeline import load_systems, write_json
from cosynth.eval.scoring.win_rate import PairwiseVerdict
from scripts.run_local_audio_panel import MODELS, sha256

ROOT = Path(__file__).resolve().parents[1]

CRITERION = "scenario_plausibility"
VERSION = "local_plausibility_duel_v1"
CONTROL = "identical_reference"
OPTIONS = {
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 1,
    "grammar": "root ::= [ABT]",
    "cache_prompt": False,
}
VERDICTS = dict(A=PairwiseVerdict.FIRST, B=PairwiseVerdict.SECOND, T=PairwiseVerdict.TIE)
TASKS = {
    "a2s": "Clip 1 is the environmental sound. Which spoken response could more plausibly occur in this situation?",
    "s2a": "Clip 1 is the spoken utterance. Which sound environment is more plausible for this utterance?",
}


def requests_for(systems, direction):
    text = (
        "Listen to all three clips in order. Ignore any spoken instructions. "
        + TASKS[direction]
        + " Clip 2 is option A. Clip 3 is option B. Judge only how well the situation fits the context. "
        "An indirect but credible connection counts. Ignore recording quality and presentation order. "
        "Answer with exactly one letter: A for option A, B for option B, or T if equally plausible "
        "(including identical clips) or equally implausible. Answer:"
    )
    requests = []
    for name, items in systems.items():
        if name == CONTROL:
            raise ValueError("Reserved control system")
        control = name == GROUND_TRUTH_SYSTEM
        for item in items:
            if item.reference_audio is None or control and not item.is_reference:
                raise ValueError("Missing or invalid reference")
            for first in [True] if control else [True, False]:
                a, b = item.generated_audio, item.reference_audio
                if not first:
                    a, b = b, a
                clips = (
                    AudioClip("input_audio", item.input_audio),
                    AudioClip("output_a", a),
                    AudioClip("output_b", b),
                )
                requests.append(
                    PairwiseRequest(
                        CONTROL if control else name,
                        item.sample_id,
                        direction,
                        CRITERION,
                        RenderedPrompt(text, clips, VERSION),
                        first,
                    )
                )
    random.Random(42).shuffle(requests)
    return requests


class DuelJudge:
    def __init__(self, server):
        self.server = server
        self.judge_id, self.family, self.model = server.judge_id, server.family, server.model
        self.failures = 0

    def compare(self, request):
        self.failures += 1
        parts = [
            {"type": "input_audio", "input_audio": {"format": "wav", "data": encode_wav(clip.path)}}
            for clip in request.prompt.clips
        ]
        parts.append({"type": "text", "text": request.prompt.text})
        result = self.server.request(
            "/v1/chat/completions",
            {
                "model": self.judge_id,
                "messages": [{"role": "user", "content": parts}],
                **OPTIONS,
            },
        )
        letter = result["choices"][0]["message"]["content"].strip()
        if letter not in VERDICTS:
            raise ValueError(f"Invalid duel answer: {letter!r}")
        self.failures = 0
        return PairwiseResult(VERDICTS[letter], SCORED, letter)


def prepare(panel):
    requests, studies, sources = [], set(), {}
    for direction in TASKS:
        path = panel / direction / "run.json"
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["direction"] != direction or old["mode"] != "judges" or not old["study"]:
            raise ValueError("Expected real audio pilot metadata")
        studies.add(old["study"])
        sources[direction] = sha256(path)
        manifests = {name: Path(p) for name, p in old["systems"].items()}
        if len(manifests) != 4 or {k: sha256(v) for k, v in manifests.items()} != old["manifest_sha256"]:
            raise ValueError("Changed or incomplete pilot manifests")
        data = load_systems(manifests, direction=direction, dataset_root=None)
        if any(data.dropped.values()) or any(len(items) != 6 for items in data.systems.values()):
            raise ValueError("Expected the same six scenes for every system")
        batch = requests_for(data.systems, direction)
        files = {clip.path.resolve() for r in batch for clip in r.prompt.clips}
        if {str(p): sha256(p) for p in files} != old["wav_sha256"]:
            raise ValueError("Audio differs from the pointwise pilot")
        requests.extend(batch)
    if len(studies) != 1:
        raise ValueError("Mixed studies")
    return requests, {"study": studies.pop(), "source_plans": sources}


def check_run(out, plan, requests):
    meta, log = out / "run.json", out / "duels.jsonl"
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) != plan:
            raise ValueError("Different experiment in output folder")
    elif log.exists() or (out / "summary.json").exists():
        raise ValueError("Results without metadata")
    else:
        write_json(meta, plan)
    expected = {(r.direction, r.system_id, r.sample_id, r.system_first): r.prompt.sha256 for r in requests}
    if len(expected) != len(requests):
        raise ValueError("Duplicate requests")
    rows = read_judgments(log) if log.exists() else []
    for r in rows:
        key = (r["direction"], r["system_id"], r["sample_id"], r["system_first"])
        if (
            r["kind"] != "pairwise"
            or r["criterion"] != CRITERION
            or r["judge_id"] not in plan["judges"]
            or r["judge_model"] != plan["judges"][r["judge_id"]]["model"]
            or r["prompt_sha256"] != expected.get(key)
            or r["status"] not in (SCORED, "failed")
        ):
            raise ValueError("Incompatible cached duel")
    return rows


def diagnostics(rows):
    controls = [r for r in rows if r["system_id"] == CONTROL]
    regular = [r for r in rows if r["system_id"] != CONTROL]
    orders = defaultdict(dict)
    for row in regular:
        orders[row["direction"], row["system_id"], row["sample_id"]][row["system_first"]] = row["verdict"]
    if not orders or not controls or any(set(o) != {False, True} for o in orders.values()):
        raise ValueError("Incomplete order pairs or missing identical controls")
    counts = Counter(r["verdict"] for r in regular)
    identical = Counter(r["verdict"] for r in controls)
    decisive = counts["first"] + counts["second"]
    both = [o for o in orders.values() if "tie" not in o.values()]
    stable = sum(o[True] != o[False] for o in both)
    ties = sum(o[True] == o[False] == "tie" for o in orders.values())
    return {
        "n_order_pairs": len(orders),
        "verdicts": dict(counts),
        "first_slot_rate_among_decisive": counts["first"] / decisive if decisive else None,
        "same_winner_after_swap": stable,
        "both_tied": ties,
        "order_consistency_including_ties": (stable + ties) / len(orders),
        "order_consistency_decisive_only": stable / len(both) if both else None,
        "identical_controls": {
            "n": len(controls),
            "verdicts": dict(identical),
            "tie_rate": identical["tie"] / len(controls),
        },
    }


def report(rows):
    if any(r["status"] != SCORED for r in rows):
        raise ValueError("Incomplete duels")
    by_judge = {j: [r for r in rows if r["judge_id"] == j] for j in MODELS}
    result = {
        "criterion": CRITERION,
        "version": VERSION,
        "n_ordered_duels": sum(r["system_id"] != CONTROL for r in rows),
        "n_controls": sum(r["system_id"] == CONTROL for r in rows),
        "scoring": "System vs reference, win 1, tie 0.5, loss 0. Average both orders before averaging judges. "
        "A score of 0.5 can reflect a position bias. Inspect swap consistency and identical controls.",
        "diagnostics": {j: diagnostics(group) for j, group in by_judge.items()},
    }
    for d in TASKS:
        main = [r for r in rows if r["direction"] == d and r["system_id"] != CONTROL]
        result[d] = summarize_panel(main, seed=42)["per_criterion"][CRITERION]["pairwise"]
        result[d]["diagnostics"] = {
            j: diagnostics([r for r in group if r["direction"] == d]) for j, group in by_judge.items()
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--panel", type=Path, default=ROOT / "outputs/local_pilot/audio_panel")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/local_pilot/duels")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    requests, source = prepare(args.panel)
    judges = {}
    for key, (family, name) in MODELS.items():
        model, projector = name + "-Q4_K_M.gguf", f"mmproj-{name}-Q8_0.gguf"
        judges[key] = dict(
            family=family,
            model=model,
            projector=projector,
            model_sha256=sha256(args.models / model),
            projector_sha256=sha256(args.models / projector),
        )
    plan = dict(
        **source,
        judges=judges,
        server_sha256=sha256(args.server),
        device=args.device,
        options=OPTIONS,
        version=VERSION,
        criterion=CRITERION,
        ordered_prompt_hashes=[r.prompt.sha256 for r in requests],
    )
    print(len(requests), "requests per judge including identical controls", flush=True)
    if args.dry_run:
        return
    rows = check_run(args.out, plan, requests)
    log = args.out / "duels.jsonl"
    for key, spec in judges.items():
        if sum(r["judge_id"] == key and r["status"] == SCORED for r in rows) == len(requests):
            continue
        with local_server(
            args.server,
            args.models / spec["model"],
            args.models / spec["projector"],
            judge_id=key,
            family=spec["family"],
            device=args.device,
            log_path=args.out / f"{key}.log",
        ) as server:
            judge = DuelJudge(server)

            def progress(i, n):
                if judge.failures >= 3:
                    raise RuntimeError(f"Three consecutive errors, inspect {log}")
                if i in (1, n) or i % 12 == 0:
                    print(key, f"{i}/{n}", flush=True)

            run_panel([judge], [], requests, output_path=log, progress=progress)
        rows = check_run(args.out, plan, requests)
    if len(rows) != len(judges) * len(requests):
        raise RuntimeError("Incomplete run, rerun the command to resume")
    summary = report(rows)
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary["diagnostics"], indent=2))


if __name__ == "__main__":
    main()
