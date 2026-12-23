"""Panel runner + summary against synthetic judges with a known latent truth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cosynth.eval.io.manifest import GROUND_TRUTH_SYSTEM, EvalItem
from cosynth.eval.judges.protocol import FAILED, AudioClip, RenderedPrompt
from cosynth.eval.judges.runner import build_requests, record_key, run_panel
from cosynth.eval.judges.stub import SyntheticJudge
from cosynth.eval.judges.summary import summarize_panel

CRITERIA = ("scenario_plausibility", "perceptual_audio_quality")
TRUE_QUALITY = {GROUND_TRUTH_SYSTEM: 1.0, "good": 0.5, "mid": 0.0, "bad": -0.8}


class FakePrompts:
    def pointwise(self, item, criterion):
        return RenderedPrompt(
            f"grade {criterion}",
            (AudioClip("input_audio", item.input_audio), AudioClip("out", item.generated_audio)),
            "fake_v1",
        )

    def pairwise(self, *, direction, criterion, context, output_a, output_b):
        return RenderedPrompt(
            f"compare {criterion}",
            (
                AudioClip("input_audio", context),
                AudioClip("output_a", output_a),
                AudioClip("output_b", output_b),
            ),
            "fake_pair_v1",
        )


def make_systems(n_samples: int, systems=TRUE_QUALITY) -> dict[str, list[EvalItem]]:
    out = {}
    for system in systems:
        out[system] = [
            EvalItem(
                sample_id=f"x{i:04d}",
                system_id=system,
                direction="s2a",
                input_audio=Path(f"/d/speech/x{i}.wav"),
                generated_audio=Path(f"/d/audio/x{i}.wav")
                if system == GROUND_TRUTH_SYSTEM
                else Path(f"/r/{system}/x{i}.wav"),
                reference_audio=Path(f"/d/audio/x{i}.wav"),
            )
            for i in range(n_samples)
        ]
    return out


def latent(sample_noise_sd: float = 0.4, seed: int = 0):
    rng = np.random.default_rng(seed)
    item_effect = {}

    def quality(system, sample, criterion):
        if sample not in item_effect:
            item_effect[sample] = rng.normal(0.0, sample_noise_sd)
        return TRUE_QUALITY[system] + item_effect[sample]

    return quality


def test_request_counts_and_order_swap():
    systems = make_systems(5)
    point, pair = build_requests(systems, FakePrompts(), criteria=CRITERIA)
    assert len(point) == 4 * 5 * 2
    assert len(pair) == 3 * 5 * 2 * 2
    assert all(r.system_id != GROUND_TRUTH_SYSTEM for r in pair)
    by_key = {(r.system_id, r.sample_id, r.criterion, r.system_first): r for r in pair}
    first = by_key[("good", "x0000", "scenario_plausibility", True)].prompt.clips
    second = by_key[("good", "x0000", "scenario_plausibility", False)].prompt.clips
    assert first[1].path == second[2].path == Path("/r/good/x0.wav")
    assert first[2].path == second[1].path == Path("/d/audio/x0.wav")


def test_build_requests_rejects_mixed_directions():
    systems = make_systems(2)
    bad = systems["good"][0]
    systems["good"][0] = EvalItem(
        bad.sample_id, bad.system_id, "a2s", bad.input_audio, bad.generated_audio, bad.reference_audio
    )
    with pytest.raises(ValueError, match="one direction"):
        build_requests(systems, FakePrompts(), criteria=CRITERIA)


def test_panel_recovers_true_ranking_across_heterogeneous_judges():
    """Judges disagree on scale and offset; z-normalized panel still ranks by truth."""
    quality = latent()
    judges = [
        SyntheticJudge("strict", quality, offset=2.2, scale=1.2, noise_sd=0.4, seed=1),
        SyntheticJudge("lenient", quality, offset=3.8, scale=0.4, noise_sd=0.2, seed=2),
        SyntheticJudge("noisy", quality, offset=3.0, scale=1.0, noise_sd=0.8, seed=3),
    ]
    point, pair = build_requests(make_systems(120), FakePrompts(), criteria=CRITERIA)
    summary = summarize_panel(run_panel(judges, point, pair), n_bootstrap=500)

    truth = sorted(TRUE_QUALITY, key=lambda s: -TRUE_QUALITY[s])
    for criterion in CRITERIA:
        panel = summary["per_criterion"][criterion]["panel"]
        assert panel["ranking"] == truth
        assert panel["ranking_stable_leave_one_out"] is True
        assert panel["n_units"] == 4 * 120
        per_judge = summary["per_criterion"][criterion]["per_judge"]
        # Raw means sit on different scales, which is why the panel z-normalizes.
        assert per_judge["lenient"]["mid"]["mean"] > per_judge["strict"]["mid"]["mean"] + 1.0
        agreement = summary["per_criterion"][criterion]["agreement"]
        assert agreement["alpha_interval_z"] > agreement["alpha_interval_raw"]
    assert summary["overall"]["panel"]["ranking"] == truth


def test_pooled_z_is_invariant_to_affine_rescaling_of_a_judge():
    rng = np.random.default_rng(4)
    records = []
    for system, shift in (("a", 0.5), ("b", 0.0)):
        for i in range(30):
            x = float(np.clip(3 + shift + rng.normal(0, 0.5), 1, 5))
            for judge, value in (("j1", x), ("j2", 2.0 * x - 1.0)):
                records.append(_point(judge, system, f"s{i}", "c", value))
    summary = summarize_panel(records, n_bootstrap=200)
    block = summary["per_criterion"]["c"]
    assert block["agreement"]["alpha_interval_z"] == pytest.approx(1.0)
    assert block["agreement"]["alpha_interval_raw"] < 0.5
    ranking = block["panel"]["per_judge_ranking"]
    assert ranking["j1"] == ranking["j2"] == block["panel"]["ranking"]
    # Pooled (not per-system) normalization keeps the between-system gap.
    gap = block["panel"]["per_system"]["a"]["mean"] - block["panel"]["per_system"]["b"]["mean"]
    assert gap > 0.5


def test_debiased_win_rate_cancels_pure_position_bias():
    def equal_quality(system, sample, criterion):
        return 0.0

    judge = SyntheticJudge("biased", equal_quality, position_bias=2.0, seed=7)
    n = 600
    point, pair = build_requests(
        make_systems(n, {GROUND_TRUTH_SYSTEM: 0, "sys": 0}), FakePrompts(), criteria=("c",)
    )
    summary = summarize_panel(run_panel([judge], [], pair), n_bootstrap=500)
    stats = summary["per_criterion"]["c"]["pairwise"]["per_judge"]["biased"]
    p_first = 1 / (1 + np.exp(-2.0))
    assert stats["first_slot_rate"] == pytest.approx(
        p_first, abs=4 * np.sqrt(p_first * (1 - p_first) / (2 * n))
    )
    # Per-sample debiased points have sd ≤ 0.5, so 4 SE ≤ 4 * 0.5 / sqrt(n).
    assert stats["win_rate"]["sys"]["mean"] == pytest.approx(0.5, abs=4 * 0.5 / np.sqrt(n))
    expected_consistency = 2 * p_first * (1 - p_first)
    assert stats["order_consistency"]["sys"] == pytest.approx(expected_consistency, abs=0.06)


def test_win_rate_orders_systems_by_quality_vs_reference():
    quality = latent(sample_noise_sd=0.0)
    judges = [SyntheticJudge("j1", quality, seed=1), SyntheticJudge("j2", quality, seed=2, position_bias=0.8)]
    point, pair = build_requests(make_systems(200), FakePrompts(), criteria=("c",))
    pairwise = summarize_panel(run_panel(judges, [], pair), n_bootstrap=300)["per_criterion"]["c"]["pairwise"]
    rates = {s: pairwise["panel_win_rate"][s]["mean"] for s in ("good", "mid", "bad")}
    assert rates["good"] > rates["mid"] > rates["bad"]
    assert rates["good"] < 0.5  # every system is worse than the reference here


def test_failures_are_recorded_and_excluded_from_complete_cases():
    class Flaky(SyntheticJudge):
        def score(self, request):
            if request.sample_id.endswith("3"):
                raise RuntimeError("backend timeout")
            return super().score(request)

    quality = latent()
    judges = [SyntheticJudge("a", quality, seed=1), Flaky("b", quality, seed=2)]
    point, _ = build_requests(make_systems(20), FakePrompts(), criteria=("c",), pairwise=False)
    records = run_panel(judges, point)
    failed = [r for r in records if r["status"] == FAILED]
    assert len(failed) == 4 * 2  # samples x0003, x0013 for 4 systems
    assert all("backend timeout" in r["error"] for r in failed)
    block = summarize_panel(records, n_bootstrap=100)["per_criterion"]["c"]
    assert block["panel"]["n_units"] == 4 * 18
    assert block["status_counts"]["b"] == {"scored": 72, "failed": 8}
    assert block["per_judge"]["a"]["good"]["n"] == 20


def test_resume_skips_done_judgments(tmp_path):
    calls = {"n": 0}

    class Counting(SyntheticJudge):
        def score(self, request):
            calls["n"] += 1
            return super().score(request)

    judge = Counting("j", latent(), seed=1)
    point, _ = build_requests(make_systems(10), FakePrompts(), criteria=CRITERIA, pairwise=False)
    out = tmp_path / "judgments.jsonl"
    first = run_panel([judge], point, output_path=out)
    assert calls["n"] == len(point) == 80

    lines = out.read_text().splitlines()
    out.write_text("\n".join(lines[:30]) + "\n")
    calls["n"] = 0
    resumed = run_panel([judge], point, output_path=out)
    assert calls["n"] == 50
    assert len(resumed) == 80
    assert len({record_key(r) for r in resumed}) == 80
    stored = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(r["score"] for r in stored) == sorted(r["score"] for r in first)


def test_overall_is_mean_over_criteria_of_panel_scores():
    records = []
    for criterion, values in (("c1", {"a": 4.0, "b": 2.0}), ("c2", {"a": 1.0, "b": 5.0})):
        for system, value in values.items():
            for i in range(4):
                records.append(_point("j", system, f"s{i}", criterion, value + 0.1 * i))
    summary = summarize_panel(records, n_bootstrap=100)
    per_c = {c: summary["per_criterion"][c]["panel"]["per_system"] for c in ("c1", "c2")}
    overall = summary["overall"]["panel"]["per_system"]
    for system in ("a", "b"):
        assert overall[system]["mean"] == pytest.approx(
            (per_c["c1"][system]["mean"] + per_c["c2"][system]["mean"]) / 2
        )
    raw = summary["overall"]["per_judge"]["j"]["per_system"]
    assert raw["a"]["mean"] == pytest.approx(
        np.mean([4.0 + 0.1 * i for i in range(4)] + [1.0 + 0.1 * i for i in range(4)])
    )


def _point(judge, system, sample, criterion, score):
    return {
        "kind": "pointwise",
        "judge_id": judge,
        "judge_family": "f",
        "judge_model": "m",
        "system_id": system,
        "sample_id": sample,
        "criterion": criterion,
        "status": "scored",
        "score": score,
        "system_first": None,
    }
