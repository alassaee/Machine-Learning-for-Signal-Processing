import base64
import json
import math
from pathlib import Path

import pytest

from cosynth.eval.io.manifest import EvalItem
from cosynth.eval.judges.llama_local import LocalPrompts, LoopbackJudge, grade_response
from cosynth.eval.judges.protocol import AudioClip, RenderedPrompt
from scripts.run_local_audio_panel import reuse_subset, shifted_references


def test_reuse_only_unchanged_subset_and_never_overwrite(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    plan = dict(
        mode="judges",
        direction="s2a",
        study="v1",
        judges={"j": {}},
        criteria=["c"],
        weights={"c": 1},
        server_sha256="server",
        prompt_source={},
        control_requests_per_judge=1,
        pairwise_requests_per_judge=0,
        manifest_sha256={"a": "a1"},
        wav_sha256={"wav": "w1"},
        items_per_system={"a": 5},
    )
    (old / "run.json").write_text(json.dumps(plan))
    for name in ("judgments.jsonl", "control.jsonl"):
        (old / name).write_text("previous")
    for change in (
        dict(wav_sha256={"wav": "other"}),
        dict(study="new"),
        dict(manifest_sha256={}),
        dict(judges={"j2": {}}),
        dict(criteria=["d"]),
    ):
        with pytest.raises(ValueError):
            reuse_subset(old, new, {**plan, **change})
    assert not list(new.iterdir())
    (new / "judgments.jsonl").write_text("latest")
    reuse_subset(old, new, {**plan, "manifest_sha256": {"a": "a1", "b": "b1"}})
    assert (new / "judgments.jsonl").read_text() == "latest"
    assert (new / "control.jsonl").read_text() == "previous"


def response(probs, *, logs=False, text="2"):
    values = [
        {"token": str(i), **({"logprob": math.log(p)} if logs else {"prob": p})}
        for i, p in enumerate(probs, 1)
    ]
    key = "top_logprobs" if logs else "top_probs"
    return {"message": {"content": text}, "logprobs": {"content": [{key: values}]}}


@pytest.mark.parametrize("logs", [True, False])
def test_grade_conditioned_on_all_five_tokens(logs):
    r = grade_response(response([0.10, 0.30, 0.05, 0.025, 0.025, 0.50], logs=logs))
    assert r.score == pytest.approx(2.15)
    assert r.text_score == 2 and r.prob_mass == pytest.approx(0.5)
    assert r.probs == pytest.approx((0.2, 0.6, 0.1, 0.05, 0.05))


@pytest.mark.parametrize(
    "choice",
    [
        response([0.1] * 4),
        response([0] * 5),
        response([0.1] * 5, text="6"),
        response([0.5] * 5),
        response([0.1] * 4 + [float("nan")]),
        response([0.1] * 4 + [-0.01]),
    ],
)
def test_invalid_or_truncated_scores_are_not_imputed(choice):
    with pytest.raises(ValueError):
        grade_response(choice)


def test_shift_only_context():
    refs = [
        EvalItem(str(i), "ground_truth", "s2a", Path(f"ctx{i}"), Path(f"x{i}"), Path(f"x{i}"))
        for i in range(3)
    ]
    shifted = shifted_references(refs)
    assert [r.input_audio for r in shifted] == [refs[1].input_audio, refs[2].input_audio, refs[0].input_audio]
    for a, b in zip(refs, shifted):
        assert a.key == b.key and a.generated_audio == b.generated_audio
    with pytest.raises(ValueError):
        shifted_references(refs[:1])
    with pytest.raises(ValueError):
        shifted_references([refs[0], refs[0]])


def test_audio_sent_in_order_without_paths_or_system_name(monkeypatch, tmp_path):
    paths = [tmp_path / f"secret{i}.wav" for i in range(2)]
    for i, path in enumerate(paths):
        path.write_bytes(b"RIFF0000WAVE" + bytes([i]))
    clips = tuple(AudioClip(role, path) for role, path in zip(["context", "output"], paths))

    class Source:
        def pointwise(self, item, criterion):
            return RenderedPrompt("feedback", clips, "paper")

        def _record(self, **kwargs):
            return {
                "instruction": "test",
                "criterion_boundary": "context",
                "rendered_rubric": "\n".join(f"Score {i}: level {i}" for i in range(1, 6)),
            }

    prompt = LocalPrompts(Source()).pointwise(EvalItem("id", "hidden", "s2a", *paths, None), "probe")
    judge = LoopbackJudge("judge", "family", "model", 1, "test")

    def fake(route, body):
        assert route == "/v1/chat/completions"
        assert "secret" not in str(body) and "hidden" not in str(body)
        parts = body["messages"][0]["content"]
        assert [base64.b64decode(p["input_audio"]["data"]) for p in parts[:-1]] == [
            p.read_bytes() for p in paths
        ]
        assert "Score 5:" in parts[-1]["text"] and "feedback" not in parts[-1]["text"]
        return {"choices": ["ok"]}

    monkeypatch.setattr(judge, "request", fake)
    assert judge.infer(prompt) == "ok"
