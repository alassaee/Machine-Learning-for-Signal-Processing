"""Eval-new: multi-judge panel on frozen generation outputs.

    # 1. plan (no model is loaded, nothing is paid)
    python scripts/eval_new.py run --direction s2a --dataset-root $TTAS_DATASET_ROOT \
        --system salm_v1=/path/run/manifest.jsonl --system baseline=/path/base/manifest.jsonl \
        --out outputs/eval_new/s2a_pilot --max-samples 100 --dry-run

    # 2. run the judges (resumable; re-run the same command after a crash)
    python scripts/eval_new.py run ... --judges qwen3_omni,gemini,openai_audio --allow-api

    # 3. aggregate judgments.jsonl into summary.json
    python scripts/eval_new.py summarize --out outputs/eval_new/s2a_pilot

    # 4. compare with Eval-paper results collected by scripts/eval_paper.py
    python scripts/eval_new.py compare --out outputs/eval_new/s2a_pilot \
        --paper outputs/eval_paper/s2a/paper_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.eval.compare import anchor_agreement, compare_systems, panel_columns
from cosynth.eval.judges.api_base import file_sha256
from cosynth.eval.judges.prompts import PAPER_CRITERIA, SpeechAudioLMPrompts
from cosynth.eval.judges.protocol import ABSTAINED, FAILED, SCORED
from cosynth.eval.judges.runner import build_requests, read_judgments, run_panel
from cosynth.eval.judges.stub import SyntheticJudge, SyntheticPrompts
from cosynth.eval.judges.summary import summarize_panel
from cosynth.eval.metrics.speechaudiolm import HIGHER_IS_BETTER
from cosynth.eval.metrics.wer import native_wer
from cosynth.eval.pipeline import (
    build_judge,
    estimate_calls,
    load_systems,
    parse_system_args,
    write_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    args = parse_args()
    args.func(args)


def comma_list(value: str, option: str) -> list[str]:
    values = [part.strip() for part in value.split(",")]
    if not all(values) or len(values) != len(set(values)):
        raise SystemExit(f"{option} must contain distinct, non-empty names")
    return values


def check_api_access(settings: dict, allowed: bool) -> None:
    keys = {"gemini": "GEMINI_API_KEY", "openai_audio": "OPENAI_API_KEY"}
    required = {keys[s["backend"]] for s in settings.values() if s["backend"] in keys}
    if required and not allowed:
        raise SystemExit(
            "Hosted judges send WAV files externally and may incur charges. "
            "Use --dry-run, --offline, or explicitly authorize with --allow-api."
        )
    missing = sorted(key for key in required if not os.environ.get(key, "").strip())
    if missing:
        raise SystemExit("Missing API credentials: " + ", ".join(missing))


def check_run(out: Path, plan: dict) -> None:
    """Never reuse cached judgments from a different experiment or an offline simulation."""
    meta = out / "run.json"
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) != plan:
            raise SystemExit(
                f"Incompatible run in {out}. Check the parameters or use a new output directory."
            )
    elif (out / "judgments.jsonl").exists():
        raise SystemExit(f"Judgments without metadata in {out}. Use a new output directory.")


def check_records(records: list[dict], plan: dict) -> dict:
    expected = Counter(
        {
            (judge, kind): plan[f"{kind}_requests_per_judge"]
            for judge in plan["judges"]
            for kind in ("pointwise", "pairwise")
        }
    )
    actual = Counter((r["judge_id"], r["kind"]) for r in records)
    scored = sum(r["status"] == SCORED for r in records)
    abstained = sum(r["status"] == ABSTAINED for r in records)
    failed = len(records) - scored - abstained
    return {
        "expected": expected.total(),
        "scored": scored,
        "abstained": abstained,
        "failed": failed,
        "complete": actual == expected and failed == 0 and scored > 0,
    }


def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_config()
    criteria = (
        comma_list(args.criteria, "--criteria")
        if args.criteria is not None
        else list(PAPER_CRITERIA[args.direction])
    )
    unknown = set(criteria) - set(PAPER_CRITERIA[args.direction])
    if unknown:
        raise SystemExit(f"unknown criteria for {args.direction}: {sorted(unknown)}")

    if args.offline:
        if args.judges is not None or args.allow_api:
            raise SystemExit("--offline cannot be combined with --judges or --allow-api")
        print("OFFLINE SIMULATION: synthetic scores only. No audio is judged.")
        settings = {f"synthetic_{i}": {"backend": "synthetic", "seed": i} for i in range(3)}
        prompts = SyntheticPrompts()
        weights = {c: 1.0 / len(criteria) for c in criteria}
        source = {"pointwise_prompt_version": "synthetic"}
    else:
        names = comma_list(
            args.judges if args.judges is not None else "qwen3_omni,gemini,openai_audio", "--judges"
        )
        missing = [name for name in names if name not in cfg.eval.judges]
        if missing:
            raise SystemExit(f"judges not configured in configs/base.yaml eval.judges: {missing}")
        settings = {name: dict(cfg.eval.judges[name]) for name in names}
        if not args.dry_run:
            check_api_access(settings, args.allow_api)
        root = Path(args.speechaudiolm_root or cfg.eval.speechaudiolm_root).expanduser()
        prompts = SpeechAudioLMPrompts(REPO_ROOT / root)
        paper_weights = prompts.criterion_weights(args.direction)
        weights = {c: paper_weights[c] for c in criteria}
        source = {
            "speechaudiolm_root": str(prompts.source.root),
            "speechaudiolm_commit": prompts.source.commit,
            "pointwise_prompt_version": prompts.source.pointwise_version,
        }

    manifests = parse_system_args(args.system)
    dataset_root = Path(
        args.dataset_root or os.environ.get("TTAS_DATASET_ROOT") or cfg.paths.ttas
    ).expanduser()
    system_set = load_systems(
        manifests,
        direction=args.direction,
        dataset_root=dataset_root,
        max_samples=args.max_samples,
    )
    pointwise, pairwise = build_requests(
        system_set.systems,
        prompts,
        criteria=criteria,
        pairwise=not args.no_pairwise and bool(cfg.eval.pairwise),
    )
    plan = {
        "mode": "synthetic" if args.offline else "judges",
        "direction": args.direction,
        "criteria": criteria,
        "weights": weights,
        "systems": {name: str(path.resolve()) for name, path in manifests.items()},
        "manifest_sha256": {name: file_sha256(path) for name, path in manifests.items()},
        "dataset_root": str(dataset_root.resolve()),
        "items_per_system": {name: len(items) for name, items in system_set.systems.items()},
        "dropped_samples": {k: len(v) for k, v in system_set.dropped.items()},
        "pointwise_requests_per_judge": len(pointwise),
        "pairwise_requests_per_judge": len(pairwise),
        "estimated_model_calls": estimate_calls(len(pointwise), len(pairwise), settings),
        "judges": settings,
        "prompt_source": source,
    }
    if args.direction == "a2s":
        plan["native_wer"] = {
            name: native_wer(path, (item.sample_id for item in system_set.systems[name]))
            for name, path in manifests.items()
        }
    for key, value in plan.items():
        print(f"{key}: {value}")
    if args.dry_run:
        return

    out = Path(args.out)
    check_run(out, plan)
    if args.retest:
        if (
            not (out / "judgments.jsonl").is_file()
            or not check_records(read_judgments(out / "judgments.jsonl"), plan)["complete"]
        ):
            raise SystemExit("Complete the initial run before --retest.")
        out = out / "retest"
        check_run(out, plan)
    if not (out / "run.json").exists():
        write_json(out / "run.json", plan)
    if args.offline:
        judges = [
            SyntheticJudge(name, lambda *_: 0.0, seed=options["seed"] + (100 if args.retest else 0))
            for name, options in settings.items()
        ]
    else:
        judges = [
            build_judge(name, options, cache_dir=out / "api_cache") for name, options in settings.items()
        ]

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"[{done}/{total}]", flush=True)

    records = run_panel(judges, pointwise, pairwise, output_path=out / "judgments.jsonl", progress=progress)
    counts = check_records(records, plan)
    print(f"judgments={out / 'judgments.jsonl'} {counts}")
    if not counts["complete"]:
        example = next((r.get("error") for r in records if r["status"] == FAILED), "no usable scores")
        raise SystemExit(
            f"Incomplete run ({example}). Check judgments.jsonl. Rerun the same command to retry failed items."
        )


def cmd_summarize(args: argparse.Namespace) -> None:
    out = Path(args.out)
    meta = out / "run.json"
    plan = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    records = read_judgments(out / "judgments.jsonl")
    retest = out / "retest" / "judgments.jsonl"
    if not records:
        raise SystemExit("No judgments to summarize.")
    if plan.get("criteria") and set(plan["criteria"]) != {r["criterion"] for r in records}:
        raise SystemExit("Incomplete run. Resume scoring for the missing criteria before summarizing.")
    if retest.exists():
        check_run(retest.parent, plan)
    repeated = read_judgments(retest) if retest.exists() else None
    summary = summarize_panel(
        records,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        weights=plan.get("weights"),
        retest_records=repeated,
    )
    summary["mode"] = plan.get("mode", "unknown")
    if summary["mode"] == "synthetic":
        print("OFFLINE SIMULATION: synthetic scores only. No audio was judged.")
    if "native_wer" in plan:
        summary["native_wer"] = plan["native_wer"]
    if "judges" in plan:
        summary["run_counts"] = {"initial": check_records(records, plan)}
        if repeated is not None:
            summary["run_counts"]["retest"] = check_records(repeated, plan)
        print("Run counts:", summary["run_counts"])
    write_json(out / "summary.json", summary)
    for criterion, block in summary["per_criterion"].items():
        panel = block.get("panel") or {}
        print(
            f"{criterion}: ranking={panel.get('ranking')} stable_loo={panel.get('ranking_stable_leave_one_out')}"
        )
    overall = summary["overall"]["panel"]
    print(f"overall: {overall['ranking'] if overall else None}")
    print(f"summary={out / 'summary.json'}")
    if any(not counts["complete"] for counts in summary.get("run_counts", {}).values()):
        raise SystemExit("Incomplete run. Partial summary written for diagnostics only.")


def cmd_compare(args: argparse.Namespace) -> None:
    out = Path(args.out)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if summary.get("synthetic") or any(not c["complete"] for c in summary.get("run_counts", {}).values()):
        raise SystemExit("Cannot compare synthetic or incomplete results with real systems.")
    paper = json.loads(Path(args.paper).read_text(encoding="utf-8"))
    columns = dict(panel_columns(summary))
    higher = {name: True for name in columns}
    for metric, by_system in paper["metrics"].items():
        columns[f"paper.{metric}"] = by_system
        higher[f"paper.{metric}"] = HIGHER_IS_BETTER.get(metric, True)
    result = {"systems": compare_systems(columns, higher_is_better=higher)}
    if args.anchor_judge:
        records = read_judgments(out / "judgments.jsonl")
        result["anchor"] = {
            system: anchor_agreement(per_sample, records, judge_id=args.anchor_judge, system_id=system)
            for system, per_sample in paper.get("geval_criteria", {}).items()
        }
    write_json(out / "comparison.json", result)
    for name, ranking in result["systems"]["rankings"].items():
        print(f"{name}: {ranking}")
    print(f"comparison={out / 'comparison.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(required=True)

    run = sub.add_parser("run", help="build requests and run the judge panel")
    run.add_argument("--direction", choices=["a2s", "s2a"], required=True)
    run.add_argument("--system", action="append", default=[], help="NAME=MANIFEST (repeatable)")
    run.add_argument("--dataset-root", default=None, help="root for relative dataset paths in manifests")
    run.add_argument("--out", required=True)
    run.add_argument("--judges", help="comma-separated list (default: qwen3_omni,gemini,openai_audio)")
    run.add_argument(
        "--offline", action="store_true", help="test with synthetic judges only, no model or network"
    )
    run.add_argument(
        "--allow-api", action="store_true", help="authorize sending WAVs to the selected hosted judges"
    )
    run.add_argument(
        "--retest", action="store_true", help="run again with an independent cache under OUT/retest"
    )
    run.add_argument("--criteria", default=None, help="comma-separated subset of the paper criteria")
    run.add_argument("--max-samples", type=int, default=None)
    run.add_argument("--no-pairwise", action="store_true")
    run.add_argument("--speechaudiolm-root", default=None)
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(func=cmd_run)

    summarize = sub.add_parser("summarize", help="aggregate judgments.jsonl")
    summarize.add_argument("--out", required=True)
    summarize.add_argument("--n-bootstrap", type=int, default=2000)
    summarize.add_argument("--seed", type=int, default=0)
    summarize.set_defaults(func=cmd_summarize)

    compare = sub.add_parser("compare", help="compare with Eval-paper results")
    compare.add_argument("--out", required=True)
    compare.add_argument(
        "--paper", required=True, help="paper_results.json from scripts/eval_paper.py collect"
    )
    compare.add_argument("--anchor-judge", default="qwen3_omni")
    compare.set_defaults(func=cmd_compare)
    return parser.parse_args()


if __name__ == "__main__":
    main()
