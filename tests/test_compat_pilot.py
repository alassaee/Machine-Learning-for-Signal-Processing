from pathlib import Path

import pytest
import torch

from cosynth.eval.io.manifest import EvalItem
from scripts.score_compat_pilot import clips, describe, evaluate, load_study


def test_describe_control_excludes_matched_and_weights_ties():
    summary, rows = describe(torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]))
    assert [r["pair_accuracy"] for r in rows] == [1, 0.75, 0.5]
    assert [r["other_context"] for r in rows] == [0.0, 0.5, 0.0]
    assert summary["gap"] == pytest.approx(0.5)
    assert summary["n_scenes"] == 3
    assert summary["n_positive_gap"] == 2


@pytest.mark.parametrize("scores", [torch.eye(1), torch.ones(3, 2), torch.full((2, 2), torch.nan)])
def test_describe_rejects_missing_controls(scores):
    with pytest.raises(ValueError):
        describe(scores)


def test_each_negative_control_keeps_output_and_swaps_input_only():
    speech, audio = [Path("s1"), Path("s2")], [Path("a1"), Path("a2")]
    groups = {
        direction: {
            "sys": [
                EvalItem(str(i), "sys", direction, inp, out, None)
                for i, (inp, out) in enumerate(zip(inputs, outputs))
            ]
        }
        for direction, inputs, outputs in [("a2s", audio, speech), ("s2a", speech, audio)]
    }
    assert clips(groups["s2a"]["sys"][0]) == clips(groups["a2s"]["sys"][0]) == (speech[0], audio[0])
    records, _ = evaluate(
        groups,
        {p: i for i, p in enumerate(speech)},
        {p: i for i, p in enumerate(audio)},
        {"compat": torch.tensor([[1.0, 0.25], [0.5, 1.0]])},
    )
    assert [row["compat"]["other_context"] for row in records] == [0.25, 0.5, 0.5, 0.25]


def test_rejects_empty_study(tmp_path):
    with pytest.raises(ValueError, match="No listening manifests"):
        load_study(tmp_path)
