import time

import numpy as np
import pytest
import soundfile as sf
import torch

from scripts.render_selector_dev import SYSTEMS, plan, render_all, verify


def test_draw_is_reproducible_and_excludes_entire_matched_run():
    val = [f"example{i}" for i in range(125)]
    held_out = {"split": "s2a_val", "ids": val[::13]}
    settings = plan(val, held_out)
    assert settings == plan(val, held_out)
    assert settings["seed"] == settings["prior_seed"] == 714
    assert len(set(settings["ids"])) == 64
    assert set(settings["ids"]) <= set(val) - set(held_out["ids"])
    assert len(set(settings["render_seeds"])) == 64 * 4
    assert settings["steps"] == 24
    assert settings["prior_steps"] == 50 and settings["prior_guidance"] == 1.0
    with pytest.raises(ValueError):
        plan(val, {**held_out, "split": "invalid"})
    with pytest.raises(ValueError):
        plan(val + val[:1], held_out)
    with pytest.raises(ValueError):
        plan(val[:72], {**held_out, "ids": val[:10]})


def test_render_uses_paired_seeds_and_verifies_every_clip(tmp_path):
    settings = dict(
        ids=["A", "B"], n=2, n_candidates=4, render_seeds=list(range(1, 9)), sample_rate=16000, seconds=0.01
    )
    predictors = {name: torch.ones(2, 4, 3) * i for i, name in enumerate(SYSTEMS)}
    for name in SYSTEMS:
        (tmp_path / name).mkdir()
    calls = []

    def mock_render(vectors, seeds):
        calls.append((vectors[0, 0].item(), seeds))
        return [torch.full((160,), s / 10.0) for s in seeds]

    render_all(mock_render, predictors, settings, tmp_path, time.monotonic())
    assert calls == [(0, [1, 2, 3, 4]), (1, [1, 2, 3, 4]), (0, [5, 6, 7, 8]), (1, [5, 6, 7, 8])]
    verify(tmp_path, settings)
    sample = tmp_path / "regression/B_3.wav"
    assert sf.read(sample)[0].mean() == pytest.approx(0.8, abs=1e-4)
    sf.write(sample, np.zeros(160), 16000)
    with pytest.raises(ValueError, match="Invalid audio"):
        verify(tmp_path, settings)
    sample.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        verify(tmp_path, settings)
