"""Align systems by sample, configure judges and record evaluation settings."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM, EvalItem, ground_truth_items, load_eval_manifest
from cosynth.eval.judges.protocol import JudgeBackend


@dataclass(frozen=True, slots=True)
class SystemSet:
    direction: str
    systems: dict[str, list[EvalItem]]
    dropped: dict[str, list[str]]  # system -> sample ids outside the common set


def parse_system_args(values: Sequence[str]) -> dict[str, Path]:
    """``name=path/to/manifest.jsonl`` pairs from the command line."""
    out: dict[str, Path] = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"expected NAME=MANIFEST, got {value!r}")
        if name == GROUND_TRUTH_SYSTEM:
            raise ValueError(f"{GROUND_TRUTH_SYSTEM!r} is reserved for the reference clips")
        if name in out:
            raise ValueError(f"system {name!r} given twice")
        out[name] = Path(path)
    if not out:
        raise ValueError("at least one --system is required")
    return out


def load_systems(
    manifests: Mapping[str, Path],
    *,
    direction: str,
    dataset_root: Path | None,
    include_ground_truth: bool = True,
    max_samples: int | None = None,
    require_files: bool = True,
) -> SystemSet:
    """Load every system and keep only the samples that all systems generated.

    Paired comparisons need the same items in every system; ids missing anywhere are
    dropped and reported. ``max_samples`` keeps the first N common ids in sorted order.
    """
    loaded = {
        name: {
            item.sample_id: item
            for item in load_eval_manifest(
                path,
                system_id=name,
                direction=direction,
                dataset_root=dataset_root,
                require_files=require_files,
            ).items
        }
        for name, path in manifests.items()
    }
    common = sorted(set.intersection(*(set(items) for items in loaded.values())))
    if not common:
        raise ValueError("no successful samples shared by all systems")
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("--max-samples must be positive")
        common = common[:max_samples]
    keep = set(common)
    dropped = {name: sorted(set(items) - keep) for name, items in loaded.items()}
    systems = {name: [items[sid] for sid in common] for name, items in loaded.items()}

    if include_ground_truth:
        first = next(iter(systems.values()))
        for name, items in systems.items():
            for a, b in zip(first, items):
                if a.reference_audio != b.reference_audio or a.input_audio != b.input_audio:
                    raise ValueError(
                        f"{name!r} disagrees with other systems on context/reference for {a.sample_id}"
                    )
        gt = list(ground_truth_items(first))
        if len(gt) != len(first):
            raise ValueError("some items have no reference clip; cannot add the ground-truth system")
        systems = {GROUND_TRUTH_SYSTEM: gt, **systems}
    return SystemSet(direction=direction, systems=systems, dropped=dropped)


def build_judge(name: str, settings: Mapping[str, Any], *, cache_dir: Path | None) -> JudgeBackend:
    backend = settings.get("backend", name)
    if backend == "qwen3_omni":
        from cosynth.eval.judges.qwen3_omni import Qwen3OmniJudge

        return Qwen3OmniJudge(
            settings["model"],
            judge_id=name,
            max_tokens=int(settings.get("max_tokens", 512)),
            local_files_only=bool(settings.get("local_files_only", False)),
        )
    if backend in {"gemini", "openai_audio"}:
        from cosynth.eval.judges.api_base import ResponseCache

        kwargs = dict(
            judge_id=name,
            n_samples=int(settings.get("n_samples", 5)),
            temperature=float(settings.get("temperature", 1.0)),
            pairwise_temperature=float(settings.get("pairwise_temperature", 0.0)),
            max_output_tokens=int(settings.get("max_output_tokens", 2048)),
            cache=ResponseCache(cache_dir / name) if cache_dir is not None else None,
        )
        if backend == "gemini":
            from cosynth.eval.judges.gemini import GeminiJudge

            return GeminiJudge(settings["model"], **kwargs)
        from cosynth.eval.judges.openai_audio import OpenAIAudioJudge

        return OpenAIAudioJudge(settings["model"], **kwargs)
    raise ValueError(f"unknown judge backend {backend!r}")


def estimate_calls(
    n_pointwise: int,
    n_pairwise: int,
    judge_settings: Mapping[str, Mapping[str, Any]],
) -> dict[str, int]:
    """Model calls per judge, before retries and extra samples."""
    out = {}
    for name, settings in judge_settings.items():
        backend = settings.get("backend", name)
        per_point = 1 if backend == "qwen3_omni" else int(settings.get("n_samples", 5))
        out[name] = 0 if backend == "synthetic" else n_pointwise * per_point + n_pairwise
    return out


def write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
