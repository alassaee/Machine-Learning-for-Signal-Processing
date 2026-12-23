"""Eval-paper: run SpeechAudioLM's own evaluator unchanged on our manifests.

    # 1. print the evaluate.py commands (default; nothing runs)
    python scripts/eval_paper.py plan --direction s2a \
        --system salm_v1=/path/run/manifest.jsonl --evaluated-run-id pilot1 \
        --output-root outputs/eval_paper --dataset-config /path/to/ttas_dataset.json

    # 2. execute them here (on a GPU node), or paste them into your own job script
    python scripts/eval_paper.py run ...same arguments...

    # 3. gather summary.json values and per-sample G-Eval criteria into one file
    python scripts/eval_paper.py collect --direction s2a --system salm_v1=... \
        --evaluated-run-id pilot1 --output-root outputs/eval_paper
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.eval.metrics.speechaudiolm import (
    PAPER_JUDGE_METRIC,
    PAPER_OBJECTIVE_METRICS,
    evaluate_command,
    find_summaries,
    parse_evaluate_stdout,
    read_geval_criteria,
    read_summary,
    write_capabilities_config,
)
from cosynth.eval.pipeline import parse_system_args, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]


def _root(args: argparse.Namespace) -> Path:
    root = Path(args.speechaudiolm_root).expanduser()
    return root if root.is_absolute() else (REPO_ROOT / root).resolve()


def _metrics(args: argparse.Namespace) -> list[str]:
    if args.metrics:
        return [m for m in args.metrics.split(",") if m]
    return [*PAPER_OBJECTIVE_METRICS[args.direction], PAPER_JUDGE_METRIC]


def _commands(args: argparse.Namespace):
    root = _root(args)
    systems = parse_system_args(args.system)
    output_root = Path(args.output_root)
    caps = write_capabilities_config(root, systems, output_root / "model_capabilities.json")
    for system_id, manifest in systems.items():
        for metric in _metrics(args):
            yield evaluate_command(
                speechaudiolm_root=root,
                system_id=system_id,
                direction=args.direction,
                manifest=manifest,
                evaluated_run_id=args.evaluated_run_id,
                metric=metric,
                output_root=output_root,
                capabilities_config=caps,
                dataset_config=args.dataset_config,
                max_samples=args.max_samples,
                device=args.device,
                python=args.python,
            )


def cmd_plan(args: argparse.Namespace) -> None:
    for command in _commands(args):
        print(command.shell())


def cmd_run(args: argparse.Namespace) -> None:
    for command in _commands(args):
        print(f"$ {command.shell()}", flush=True)
        proc = subprocess.run(command.argv, cwd=command.cwd, capture_output=True, text=True)
        sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            raise SystemExit(f"{command.metric} failed with exit code {proc.returncode}")
        for name, path in parse_evaluate_stdout(proc.stdout, metric=command.metric)[command.metric].items():
            print(f"{command.metric}.{name}={path}")


def cmd_collect(args: argparse.Namespace) -> None:
    systems = parse_system_args(args.system)
    output_root = Path(args.output_root)
    metrics: dict[str, dict[str, float]] = {}
    geval: dict[str, dict] = {}
    sources: dict[str, dict[str, str]] = {}
    for system_id in systems:
        for metric in _metrics(args):
            found = find_summaries(
                output_root,
                direction=args.direction,
                system_id=system_id,
                metric=metric,
                evaluated_run_id=args.evaluated_run_id,
            )
            if not found:
                print(f"missing: {system_id} {metric}", file=sys.stderr)
                continue
            summary = read_summary(found[-1])
            sources.setdefault(system_id, {})[metric] = str(found[-1])
            if summary.value is not None:
                metrics.setdefault(metric, {})[system_id] = summary.value
            if metric == PAPER_JUDGE_METRIC:
                geval[system_id] = read_geval_criteria(found[-1].parent / "manifest.jsonl")
    target = output_root / args.direction / "paper_results.json"
    write_json(
        target, {"direction": args.direction, "metrics": metrics, "geval_criteria": geval, "sources": sources}
    )
    print(f"paper_results={target}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(required=True)
    for name, func in (("plan", cmd_plan), ("run", cmd_run), ("collect", cmd_collect)):
        p = sub.add_parser(name)
        p.add_argument("--direction", choices=["a2s", "s2a"], required=True)
        p.add_argument("--system", action="append", default=[], help="NAME=MANIFEST (repeatable)")
        p.add_argument("--evaluated-run-id", required=True)
        p.add_argument("--output-root", default="outputs/eval_paper")
        p.add_argument("--metrics", default=None, help="default: paper objective metrics + G-Eval")
        p.add_argument("--speechaudiolm-root", default=load_config().eval.speechaudiolm_root)
        if name != "collect":
            p.add_argument(
                "--dataset-config", default=None, help="SpeechAudioLM dataset config for your TTAS copy"
            )
            p.add_argument("--max-samples", type=int, default=None)
            p.add_argument("--device", default="cuda")
            p.add_argument("--python", default=sys.executable)
        p.set_defaults(func=func)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    arguments.func(arguments)
