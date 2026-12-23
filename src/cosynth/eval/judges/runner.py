"""Run a judge panel over several systems and record every judgment.

Every system (including the ``ground_truth`` pseudo-system) is graded pointwise on each
criterion by each judge. Every non-reference system is also compared with the ground
truth in both presentation orders. Judgments are appended to a JSONL file as they are
produced so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM, EvalItem
from cosynth.eval.judges.protocol import (
    ABSTAINED,
    FAILED,
    SCORED,
    JudgeBackend,
    PairwiseRequest,
    PairwiseResult,
    PointwiseRequest,
    PointwiseResult,
    RenderedPrompt,
    ScoreMethod,
    checked_record,
)

RECORD_SCHEMA_VERSION = 1


class PromptBuilder(Protocol):
    def pointwise(self, item: EvalItem, criterion: str) -> RenderedPrompt: ...

    def pairwise(
        self, *, direction: str, criterion: str, context: Path, output_a: Path, output_b: Path
    ) -> RenderedPrompt: ...


def build_requests(
    systems: Mapping[str, Sequence[EvalItem]],
    prompts: PromptBuilder,
    *,
    criteria: Sequence[str],
    pairwise: bool = True,
    reference_system: str = GROUND_TRUTH_SYSTEM,
) -> tuple[list[PointwiseRequest], list[PairwiseRequest]]:
    """Expand systems × samples × criteria (× both orders) into judge requests."""
    directions = {item.direction for items in systems.values() for item in items}
    if len(directions) != 1:
        raise ValueError(f"all systems must share one direction, got {sorted(directions)}")
    for system_id, items in systems.items():
        if any(item.system_id != system_id for item in items):
            raise ValueError(f"items under {system_id!r} carry a different system_id")

    pointwise_requests: list[PointwiseRequest] = []
    pairwise_requests: list[PairwiseRequest] = []
    for system_id, items in systems.items():
        for item in items:
            for criterion in criteria:
                pointwise_requests.append(
                    PointwiseRequest(
                        system_id,
                        item.sample_id,
                        item.direction,
                        criterion,
                        prompts.pointwise(item, criterion),
                    )
                )
            if not pairwise or system_id == reference_system or item.reference_audio is None:
                continue
            for criterion in criteria:
                for system_first in (True, False):
                    first, second = (
                        (item.generated_audio, item.reference_audio)
                        if system_first
                        else (item.reference_audio, item.generated_audio)
                    )
                    prompt = prompts.pairwise(
                        direction=item.direction,
                        criterion=criterion,
                        context=item.input_audio,
                        output_a=first,
                        output_b=second,
                    )
                    pairwise_requests.append(
                        PairwiseRequest(
                            system_id, item.sample_id, item.direction, criterion, prompt, system_first
                        )
                    )
    return pointwise_requests, pairwise_requests


def run_panel(
    judges: Sequence[JudgeBackend],
    pointwise_requests: Iterable[PointwiseRequest],
    pairwise_requests: Iterable[PairwiseRequest] = (),
    *,
    output_path: str | Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """Ask every judge every request; return all records (previous + new).

    A judge exception becomes a ``failed`` record. On resume only failed requests
    are retried. The log retains every attempt; consumers see one record per key.
    """
    ids = [judge.judge_id for judge in judges]
    if len(set(ids)) != len(ids):
        raise ValueError(f"judge ids must be unique, got {ids}")
    pointwise_list = list(pointwise_requests)
    pairwise_list = list(pairwise_requests)

    path = Path(output_path) if output_path is not None else None
    previous = read_judgments(path) if path is not None and path.exists() else []
    records = {record_key(r): r for r in previous}

    total = len(judges) * (len(pointwise_list) + len(pairwise_list))
    count = 0
    handle = None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a", encoding="utf-8")
    try:
        for judge in judges:
            prepare = getattr(judge, "load", None)
            for request in [*pointwise_list, *pairwise_list]:
                count += 1
                kind = "pointwise" if isinstance(request, PointwiseRequest) else "pairwise"
                key = _key(kind, judge.judge_id, request)
                old = records.get(key)
                if old and (
                    old["judge_model"] != judge.model or old["prompt_sha256"] != request.prompt.sha256
                ):
                    raise ValueError("Model or prompt changed. Use a fresh output directory.")
                if not old or old["status"] not in (SCORED, ABSTAINED):
                    if prepare is not None:
                        # Fail once on unavailable weights, before scoring any requests.
                        prepare()
                        prepare = None
                    record = _judge_one(judge, request, kind)
                    records[key] = record
                    if handle is not None:
                        handle.write(json.dumps(record, sort_keys=True) + "\n")
                        handle.flush()
                if progress is not None:
                    progress(count, total)
    finally:
        if handle is not None:
            handle.close()
    return list(records.values())


def read_judgments(path: str | Path) -> list[dict]:
    """Last attempt per request. Failed attempts remain in the raw JSONL for auditing."""
    latest = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = checked_record(json.loads(line))
                latest[record_key(record)] = record
    return list(latest.values())


def record_key(record: Mapping) -> tuple:
    return (
        record["kind"],
        record["judge_id"],
        record["direction"],
        record["system_id"],
        record["sample_id"],
        record["criterion"],
        record.get("system_first"),
    )


def _key(kind: str, judge_id: str, request: PointwiseRequest | PairwiseRequest) -> tuple:
    system_first = request.system_first if isinstance(request, PairwiseRequest) else None
    return (
        kind,
        judge_id,
        request.direction,
        request.system_id,
        request.sample_id,
        request.criterion,
        system_first,
    )


def _judge_one(judge: JudgeBackend, request: PointwiseRequest | PairwiseRequest, kind: str) -> dict:
    started = time.perf_counter()
    base = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "kind": kind,
        "judge_id": judge.judge_id,
        "judge_family": judge.family,
        "judge_model": judge.model,
        "system_id": request.system_id,
        "sample_id": request.sample_id,
        "direction": request.direction,
        "criterion": request.criterion,
        "prompt_version": request.prompt.version,
        "prompt_sha256": request.prompt.sha256,
        "system_first": request.system_first if kind == "pairwise" else None,
    }
    try:
        result = judge.score(request) if kind == "pointwise" else judge.compare(request)
    except Exception as exc:
        result = (
            PointwiseResult(None, ScoreMethod.EXPECTED_GRADE, FAILED, error=f"{type(exc).__name__}: {exc}")
            if kind == "pointwise"
            else PairwiseResult(None, FAILED, error=f"{type(exc).__name__}: {exc}")
        )
    base["seconds"] = round(time.perf_counter() - started, 4)
    base.update(_result_fields(result))
    return dict(checked_record(base))


def _result_fields(result: PointwiseResult | PairwiseResult) -> dict:
    if isinstance(result, PointwiseResult):
        return {
            "status": result.status,
            "score": result.score,
            "method": result.method.value,
            "probs": list(result.probs) if result.probs is not None else None,
            "prob_mass": result.prob_mass,
            "samples": list(result.samples),
            "text_score": result.text_score,
            "raw_responses": list(result.raw_responses),
            "error": result.error,
        }
    return {
        "status": result.status,
        "verdict": result.verdict.value if result.verdict is not None else None,
        "raw_responses": [result.raw_response] if result.raw_response else [],
        "error": result.error,
    }
