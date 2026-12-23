"""Probe sensitivity and test–retest against Monte Carlo ground truth."""

from __future__ import annotations

import math
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cosynth.eval.io.manifest import EvalItem
from cosynth.eval.judges.reliability import (
    add_noise_wav,
    mismatched_items,
    probe_sensitivity,
)
from cosynth.eval.judges.reliability import test_retest as retest


def _scores(values):
    return {f"s{i}": float(v) for i, v in enumerate(values)}


def test_probe_detects_a_real_penalty():
    rng = np.random.default_rng(0)
    base = rng.normal(3.5, 0.5, 80)
    result = probe_sensitivity(_scores(base), _scores(base - 0.6 + rng.normal(0, 0.3, 80)))
    assert result.mean_drop == pytest.approx(0.6, abs=0.15)
    assert result.fraction_penalized > 0.9
    assert result.p_value < 1e-6


def test_probe_false_positive_rate_is_nominal_under_no_effect():
    """A judge that ignores the probe must be flagged only ~5 % of the time at α=0.05."""
    rng = np.random.default_rng(1)
    rejections = 0
    trials = 400
    for _ in range(trials):
        base = rng.normal(3.0, 0.5, 40)
        probe = base + rng.normal(0, 0.4, 40)
        rejections += probe_sensitivity(_scores(base), _scores(probe)).p_value < 0.05
    rate = rejections / trials
    assert rate == pytest.approx(0.05, abs=3 * math.sqrt(0.05 * 0.95 / trials))


def test_probe_only_uses_shared_ids():
    result = probe_sensitivity({"a": 4, "b": 3, "c": 5}, {"b": 2, "c": 5, "z": 1})
    assert result.n == 2 and result.fraction_tied == 0.5


def test_retest_recovers_noise_sd_and_resolution_coverage():
    rng = np.random.default_rng(2)
    sigma, n, sims = 0.3, 100, 2000
    truth = rng.normal(3.0, 0.7, n)
    noise_sd, covered = [], 0
    for _ in range(sims):
        a = truth + rng.normal(0, sigma, n)
        b = truth + rng.normal(0, sigma, n)
        stats_ = retest(_scores(a), _scores(b))
        noise_sd.append(stats_.item_noise_sd)
        covered += abs(stats_.mean_diff) <= stats_.resolution_95
    assert np.mean(noise_sd) == pytest.approx(sigma, rel=0.02)
    # Two runs of the same judge should differ by less than the resolution 95 % of the time.
    assert covered / sims == pytest.approx(0.95, abs=0.015)


def test_retest_identical_runs():
    values = _scores([1, 2, 3, 4])
    stats_ = retest(values, values)
    assert stats_.item_noise_sd == 0 and stats_.resolution_95 == 0 and stats_.spearman == pytest.approx(1.0)


def _items(n):
    return [
        EvalItem(f"s{i}", "sys", "s2a", Path(f"/ctx/{i}.wav"), Path(f"/out/{i}.wav"), Path(f"/ref/{i}.wav"))
        for i in range(n)
    ]


@pytest.mark.parametrize("n", [2, 3, 10, 101])
def test_mismatched_items_is_a_derangement(n):
    items = _items(n)
    probes = mismatched_items(items, seed=n)
    assert sorted(p.input_audio for p in probes) == sorted(i.input_audio for i in items)
    assert all(p.input_audio != i.input_audio for p, i in zip(probes, items))
    assert all(p.generated_audio == i.generated_audio for p, i in zip(probes, items))
    assert probes == mismatched_items(items, seed=n)


def test_mismatched_items_handles_large_repeated_groups():
    items = _items(100)
    two_contexts = [replace(item, input_audio=items[i % 2].input_audio) for i, item in enumerate(items)]
    probes = mismatched_items(two_contexts, seed=12)
    assert sorted(p.input_audio for p in probes) == sorted(i.input_audio for i in two_contexts)
    assert all(probe.input_audio != item.input_audio for probe, item in zip(probes, two_contexts))
    assert probes == mismatched_items(two_contexts, seed=12)


def test_mismatched_items_rejects_a_majority_context():
    items = _items(3)
    items[1] = replace(items[1], input_audio=items[0].input_audio)
    with pytest.raises(ValueError, match="more than half"):
        mismatched_items(items)


def test_mismatched_items_allows_a_context_shared_by_half():
    items = _items(4)
    items[1] = replace(items[1], input_audio=items[0].input_audio)
    probes = mismatched_items(items)
    assert all(probe.input_audio != item.input_audio for probe, item in zip(probes, items))


@pytest.mark.parametrize("snr_db", [0.0, 10.0, 25.0])
def test_add_noise_hits_target_snr(tmp_path, snr_db):
    source = tmp_path / "tone.wav"
    t = np.arange(16000) / 16000
    tone = (8000 * np.sin(2 * np.pi * 440 * t)).astype("<i2")
    with wave.open(str(source), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(tone.tobytes())
    target = tmp_path / "noisy.wav"
    achieved = add_noise_wav(source, target, snr_db=snr_db, seed=3)
    with wave.open(str(target), "rb") as handle:
        noisy = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(float)
    measured = 10 * np.log10(np.mean(tone.astype(float) ** 2) / np.mean((noisy - tone) ** 2))
    assert measured == pytest.approx(snr_db, abs=0.1)
    assert achieved == pytest.approx(measured, abs=1e-9)
