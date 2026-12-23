"""Drive SpeechAudioLM's ``evaluate.py`` unchanged and read back its outputs.

This is the "Eval-paper" path: objective metrics (UTMOS, DNSMOS, FAD, KAD, IS) and the
paper's single-judge G-Eval are computed by the original code. This module only builds
the command lines and parses the files the runner writes::

    <output_root>/stages/<direction>/<stage>/<model>/<dataset>/<split>/<evaluated_run_id>/<metric>/<eval_run_id>/
        summary.json   # corpus/mean score under scores.primary.value
        manifest.jsonl # one row per sample (output.score, output.details.criteria for G-Eval)

``evaluate.py`` rejects models missing from its capabilities file, so new systems are
registered in a copy of that file passed with ``--capabilities-config``.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

PAPER_OBJECTIVE_METRICS = {"a2s": ("utmos", "dnsmos"), "s2a": ("fad", "kad", "inception_score")}
OPTIONAL_METRICS = {"a2s": ("asr_wer",), "s2a": ()}
PAPER_JUDGE_METRIC = "geval_audio_plausibility"
HIGHER_IS_BETTER = {
    "utmos": True,
    "dnsmos": True,
    "asr_wer": False,
    "fad": False,
    "kad": False,
    "inception_score": True,
    PAPER_JUDGE_METRIC: True,
}
_TASKS = {"a2s": "A2S", "s2a": "S2A"}


@dataclass(frozen=True, slots=True)
class EvaluateCommand:
    metric: str
    argv: tuple[str, ...]
    cwd: Path

    def shell(self) -> str:
        return f"cd {shlex.quote(str(self.cwd))} && {shlex.join(self.argv)}"


@dataclass(frozen=True, slots=True)
class MetricSummary:
    metric_id: str
    value: float | None
    higher_is_better: bool | None
    status: str | None
    samples: dict = field(default_factory=dict)
    statistics: dict | None = None
    path: Path | None = None


def write_capabilities_config(
    speechaudiolm_root: str | Path, system_ids: Iterable[str], output_path: str | Path
) -> Path:
    """Copy SpeechAudioLM's model capabilities and allow A2S/S2A for ``system_ids``."""
    source = Path(speechaudiolm_root) / "configs" / "model_capabilities.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    models = document.setdefault("models", {})
    for system_id in system_ids:
        entry = models.setdefault(system_id, {"tasks": []})
        entry["tasks"] = sorted(set(entry.get("tasks", [])) | set(_TASKS.values()))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def evaluate_command(
    *,
    speechaudiolm_root: str | Path,
    system_id: str,
    direction: str,
    manifest: str | Path,
    evaluated_run_id: str,
    metric: str,
    output_root: str | Path,
    capabilities_config: str | Path | None = None,
    dataset_config: str | Path | None = None,
    criteria: Sequence[str] | None = None,
    eval_run_id: str | None = None,
    max_samples: int | None = None,
    device: str = "cuda",
    python: str = "python",
) -> EvaluateCommand:
    if direction not in _TASKS:
        raise ValueError(f"direction must be a2s or s2a, got {direction!r}")
    argv = [
        python,
        "evaluate.py",
        "--model",
        system_id,
        "--stage",
        direction,
        "--direction",
        direction,
        "--evaluated-run-id",
        evaluated_run_id,
        "--manifest",
        str(Path(manifest).resolve()),
        "--metrics",
        metric,
        "--output-root",
        str(Path(output_root).resolve()),
        "--device",
        device,
    ]
    if capabilities_config is not None:
        argv += ["--capabilities-config", str(Path(capabilities_config).resolve())]
    if dataset_config is not None:
        argv += ["--dataset-config", str(Path(dataset_config).resolve())]
    if criteria:
        if metric != PAPER_JUDGE_METRIC:
            raise ValueError("criteria apply only to the G-Eval audio metric")
        argv += ["--criteria", ",".join(criteria)]
    if eval_run_id is not None:
        argv += ["--eval-run-id", eval_run_id]
    if max_samples is not None:
        argv += ["--max-samples", str(max_samples)]
    return EvaluateCommand(metric, tuple(argv), Path(speechaudiolm_root).resolve())


def parse_evaluate_stdout(stdout: str, *, metric: str | None = None) -> dict[str, dict[str, Path]]:
    """``name=path`` lines (one metric) or ``metric.name=path`` lines (several)."""
    out: dict[str, dict[str, Path]] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if "=" not in line or line.startswith("{"):
            continue
        name, value = line.split("=", 1)
        if "." in name:
            metric_name, name = name.split(".", 1)
        elif metric is not None:
            metric_name = metric
        else:
            raise ValueError("single-metric output needs the metric name")
        out.setdefault(metric_name, {})[name] = Path(value)
    return out


def read_summary(path: str | Path) -> MetricSummary:
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    metric = document.get("metric") or {}
    primary = (document.get("scores") or {}).get("primary") or {}
    value = primary.get("value")
    metric_id = metric.get("metric_id") or primary.get("name")
    return MetricSummary(
        metric_id=metric_id,
        value=float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None,
        higher_is_better=primary.get("higher_is_better", metric.get("higher_is_better")),
        status=document.get("status"),
        samples=document.get("samples") or {},
        statistics=(document.get("scores") or {}).get("statistics"),
        path=path,
    )


def read_sample_scores(manifest_path: str | Path) -> dict[str, float]:
    """Per-sample primary score of a sample-level metric (UTMOS, DNSMOS, G-Eval final)."""
    scores: dict[str, float] = {}
    for row in _rows(manifest_path):
        score = (row.get("output") or {}).get("score")
        if row.get("status") == "success" and isinstance(score, (int, float)) and not isinstance(score, bool):
            scores[row["sample_id"]] = float(score)
    return scores


def read_geval_criteria(manifest_path: str | Path) -> dict[str, dict[str, float | None]]:
    """``sample_id -> criterion -> score`` from a G-Eval audio eval manifest."""
    out: dict[str, dict[str, float | None]] = {}
    for row in _rows(manifest_path):
        details = (row.get("output") or {}).get("details") or {}
        criteria = details.get("criteria") or {}
        out[row["sample_id"]] = {
            name: (
                float(c["score"])
                if isinstance(c, dict) and isinstance(c.get("score"), (int, float))
                else None
            )
            for name, c in criteria.items()
        }
    return out


def find_summaries(
    output_root: str | Path,
    *,
    direction: str,
    system_id: str,
    metric: str,
    evaluated_run_id: str = "*",
) -> list[Path]:
    """All ``summary.json`` files for one system and metric, oldest eval run first."""
    root = Path(output_root) / "stages" / direction / direction / system_id
    return sorted(root.glob(f"*/*/{evaluated_run_id}/{metric}/*/summary.json"))


def _rows(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
