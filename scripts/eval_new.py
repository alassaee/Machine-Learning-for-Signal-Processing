"""Eval-new: multi-judge panel on frozen generation outputs.

    # 1. plan (no model is loaded, nothing is paid)
    python scripts/eval_new.py run --direction s2a --dataset-root $TTAS_DATASET_ROOT \
        --system salm_v1=/path/run/manifest.jsonl --system baseline=/path/base/manifest.jsonl \
        --out outputs/eval_new/s2a_pilot --max-samples 100 --dry-run

    # 2. run the judges (resumable; re-run the same command after a crash)
    python scripts/eval_new.py run ... --judges qwen3_omni,gemini,openai_audio

    # 3. aggregate judgments.jsonl into summary.json
    python scripts/eval_new.py summarize --out outputs/eval_new/s2a_pilot

    # 4. compare with Eval-paper results collected by scripts/eval_paper.py
    python scripts/eval_new.py compare --out outputs/eval_new/s2a_pilot \
        --paper outputs/eval_paper/s2a/paper_results.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cosynth.config import load_config  # noqa: E402
from cosynth.eval.compare import anchor_agreement, compare_systems, panel_columns  # noqa: E402
from cosynth.eval.judges.prompts import PAPER_CRITERIA, SpeechAudioLMPrompts  # noqa: E402
from cosynth.eval.judges.runner import build_requests, read_judgments, run_panel  # noqa: E402
from cosynth.eval.judges.summary import summarize_panel  # noqa: E402
from cosynth.eval.metrics.speechaudiolm import HIGHER_IS_BETTER, PAPER_JUDGE_METRIC  # noqa: E402
from cosynth.eval.pipeline import (  # noqa: E402
    build_judge,
    estimate_calls,
    load_systems,
    parse_system_args,
    write_json,
)


def main() -> None:
    args = parse_args()
    args.func(args)


def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_config()
    eval_cfg = cfg.eval
    root = Path(args.speechaudiolm_root or eval_cfg.speechaudiolm_root).expanduser()
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()
    prompts = SpeechAudioLMPrompts(root)
    criteria = tuple(args.criteria.split(",")) if args.criteria else PAPER_CRITERIA[args.direction]
    unknown = set(criteria) - set(PAPER_CRITERIA[args.direction])
    if unknown:
        raise SystemExit(f"unknown criteria for {args.direction}: {sorted(unknown)}")

    system_set = load_systems(
        parse_system_args(args.system),
        direction=args.direction,
        dataset_root=Path(args.dataset_root) if args.dataset_root else None,
        max_samples=args.max_samples,
    )
    pointwise, pairwise = build_requests(
        system_set.systems, prompts, criteria=criteria, pairwise=not args.no_pairwise and bool(eval_cfg.pairwise)
    )
    judge_names = [j for j in args.judges.split(",") if j]
    all_settings = {name: dict(settings) for name, settings in eval_cfg.judges.items()}
    missing = [j for j in judge_names if j not in all_settings]
    if missing:
        raise SystemExit(f"judges not configured in configs/base.yaml eval.judges: {missing}")
    settings = {j: all_settings[j] for j in judge_names}

    out = Path(args.out)
    n_items = {name: len(items) for name, items in system_set.systems.items()}
    plan = {
        "direction": args.direction,
        "criteria": list(criteria),
        "systems": {name: str(path) for name, path in parse_system_args(args.system).items()},
        "items_per_system": n_items,
        "dropped_samples": {k: len(v) for k, v in system_set.dropped.items()},
        "pointwise_requests_per_judge": len(pointwise),
        "pairwise_requests_per_judge": len(pairwise),
        "estimated_model_calls": estimate_calls(len(pointwise), len(pairwise), settings),
        "judges": settings,
        "prompt_source": {
            "speechaudiolm_root": str(prompts.source.root),
            "speechaudiolm_commit": prompts.source.commit,
            "pointwise_prompt_version": prompts.source.pointwise_version,
        },
    }
    for key, value in plan.items():
        print(f"{key}: {value}")
    if args.dry_run:
        return

    write_json(out / "run.json", plan)
    judges = [build_judge(name, settings[name], cache_dir=out / "api_cache") for name in judge_names]

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"[{done}/{total}]", flush=True)

    run_panel(judges, pointwise, pairwise, output_path=out / "judgments.jsonl", progress=progress)
    print(f"judgments={out / 'judgments.jsonl'}")


def cmd_summarize(args: argparse.Namespace) -> None:
    out = Path(args.out)
    records = read_judgments(out / "judgments.jsonl")
    summary = summarize_panel(records, n_bootstrap=args.n_bootstrap, seed=args.seed)
    write_json(out / "summary.json", summary)
    for criterion, block in summary["per_criterion"].items():
        panel = block.get("panel") or {}
        print(f"{criterion}: ranking={panel.get('ranking')} stable_loo={panel.get('ranking_stable_leave_one_out')}")
    overall = summary["overall"]["panel"]
    print(f"overall: {overall['ranking'] if overall else None}")
    print(f"summary={out / 'summary.json'}")


def cmd_compare(args: argparse.Namespace) -> None:
    import json

    out = Path(args.out)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)

    run = sub.add_parser("run", help="build requests and run the judge panel")
    run.add_argument("--direction", choices=["a2s", "s2a"], required=True)
    run.add_argument("--system", action="append", default=[], help="NAME=MANIFEST (repeatable)")
    run.add_argument("--dataset-root", default=None, help="root for relative dataset paths in manifests")
    run.add_argument("--out", required=True)
    run.add_argument("--judges", default="qwen3_omni,gemini,openai_audio")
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
    compare.add_argument("--paper", required=True, help="paper_results.json from scripts/eval_paper.py collect")
    compare.add_argument("--anchor-judge", default="qwen3_omni")
    compare.set_defaults(func=cmd_compare)
    return parser.parse_args()


if __name__ == "__main__":
    main()
