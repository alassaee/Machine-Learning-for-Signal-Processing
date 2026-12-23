"""Measure judge repeatability and sensitivity to noise or mismatched context."""

from __future__ import annotations

import math
import wave
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import stats

from cosynth.eval.io.manifest import EvalItem


@dataclass(frozen=True, slots=True)
class ProbeSensitivity:
    n: int
    mean_original: float
    mean_probe: float
    mean_drop: float
    fraction_penalized: float
    fraction_tied: float
    standardized_drop: float
    p_value: float


@dataclass(frozen=True, slots=True)
class TestRetest:
    n: int
    mean_diff: float
    mean_abs_diff: float
    item_noise_sd: float
    resolution_95: float
    spearman: float | None


def probe_sensitivity(original: Mapping[str, float], probe: Mapping[str, float]) -> ProbeSensitivity:
    """Paired comparison on shared sample ids; one-sided Wilcoxon for original > probe."""
    ids = sorted(set(original) & set(probe))
    if len(ids) < 2:
        raise ValueError("need at least two paired samples")
    a = np.array([original[i] for i in ids], dtype=np.float64)
    b = np.array([probe[i] for i in ids], dtype=np.float64)
    d = a - b
    sd = float(d.std(ddof=1))
    if np.allclose(d, 0.0):
        p_value = 1.0
    else:
        p_value = float(stats.wilcoxon(a, b, alternative="greater", zero_method="wilcox").pvalue)
    return ProbeSensitivity(
        n=len(ids),
        mean_original=float(a.mean()),
        mean_probe=float(b.mean()),
        mean_drop=float(d.mean()),
        fraction_penalized=float(np.mean(d > 0)),
        fraction_tied=float(np.mean(d == 0)),
        standardized_drop=float(d.mean() / sd) if sd > 0 else (math.inf if d.mean() > 0 else 0.0),
        p_value=p_value,
    )


def test_retest(run_a: Mapping[str, float], run_b: Mapping[str, float]) -> TestRetest:
    """Re-run statistics on shared sample ids.

    With d = a − b and independent noise of sd σ on each run, sd(d) = σ√2, so
    ``item_noise_sd`` = sd(d)/√2. ``resolution_95`` = 1.96·sd(d)/√n is the half-width of
    a 95 % interval for the mean difference between two runs: differences in a system's
    mean score smaller than this are within re-run noise.
    """
    ids = sorted(set(run_a) & set(run_b))
    if len(ids) < 2:
        raise ValueError("need at least two paired samples")
    a = np.array([run_a[i] for i in ids], dtype=np.float64)
    b = np.array([run_b[i] for i in ids], dtype=np.float64)
    d = a - b
    sd = float(d.std(ddof=1))
    rho = None
    if a.std() > 0 and b.std() > 0:
        rho = float(stats.spearmanr(a, b).statistic)
    return TestRetest(
        n=len(ids),
        mean_diff=float(d.mean()),
        mean_abs_diff=float(np.abs(d).mean()),
        item_noise_sd=sd / math.sqrt(2.0),
        resolution_95=1.96 * sd / math.sqrt(len(ids)),
        spearman=rho,
    )


test_retest.__test__ = False  # not a pytest test despite the name
TestRetest.__test__ = False


def mismatched_items(items: Sequence[EvalItem], *, seed: int = 0) -> tuple[EvalItem, ...]:
    """Pair every output with another sample's context clip (no item keeps its own).

    A judge that grades context-aware criteria must score these lower than the
    matched originals; output-only criteria (perceptual quality) should not move.
    """
    n = len(items)
    if n < 2:
        raise ValueError("need at least two items to mismatch")
    rng = np.random.default_rng(seed)
    contexts = [item.input_audio for item in items]
    counts = Counter(contexts)
    if len(counts) < 2:
        raise ValueError("all items share the same context clip")
    # Each occurrence needs a distinct position occupied by a different clip.
    largest_group = max(counts.values())
    if largest_group > n // 2:
        raise ValueError("cannot mismatch items when one context clip occurs more than half the time")
    for _ in range(64):
        perm = rng.permutation(n)
        if all(contexts[perm[i]] != contexts[i] for i in range(n)):
            break
    else:
        # Repeated contexts can make rejection sampling impractical. Group equal
        # clips and rotate by the longest group so no clip overlaps its own group.
        grouped = sorted(rng.permutation(n), key=contexts.__getitem__)
        perm[grouped] = np.roll(grouped, largest_group)
    return tuple(
        replace(item, system_id=f"{item.system_id}+mismatched", input_audio=contexts[perm[i]])
        for i, item in enumerate(items)
    )


def add_noise_wav(source: str | Path, target: str | Path, *, snr_db: float, seed: int = 0) -> float:
    """Write ``source`` plus white Gaussian noise at ``snr_db``; return the achieved SNR."""
    with wave.open(str(source), "rb") as handle:
        params = handle.getparams()
        if params.sampwidth != 2:
            raise ValueError("only 16-bit PCM WAV is supported")
        raw = handle.readframes(params.nframes)
    signal = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    power = float(np.mean(signal**2))
    if power == 0.0:
        raise ValueError("source is silent; SNR is undefined")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=signal.shape)
    noise *= math.sqrt(power / (10 ** (snr_db / 10.0)) / float(np.mean(noise**2)))
    mixed = np.clip(np.round(signal + noise), -32768, 32767)
    achieved = 10.0 * math.log10(power / float(np.mean((mixed - signal) ** 2)))
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as handle:
        handle.setparams(params)
        handle.writeframes(mixed.astype("<i2").tobytes())
    return achieved
