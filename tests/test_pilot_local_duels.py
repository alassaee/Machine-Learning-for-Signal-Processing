import base64
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from cosynth.eval.io.manifest import EvalItem, ground_truth_items
from cosynth.eval.judges.runner import run_panel
from scripts import pilot_local_duels as duels
from scripts.pilot_local_duels import CONTROL, MODELS, DuelJudge, check_run, report, requests_for


def inputs(tmp_path):
    requests = []
    for d in ("a2s", "s2a"):
        items = []
        for i in range(6):
            a, b, c = [tmp_path / f"hidden_{d}_{i}_{j}.wav" for j in range(3)]
            for j, path in enumerate((a, b, c)):
                path.write_bytes(b"RIFF0000WAVE" + bytes([j]))
            items.append(EvalItem(str(i), "ours", d, a, b, c))
        requests.extend(requests_for({"ground_truth": list(ground_truth_items(items)), "ours": items}, d))
    return requests


def mock_judge(key, reply):
    return DuelJudge(SimpleNamespace(judge_id=key, family=key, model="test", request=reply))


def test_blind_three_clips_with_identical_controls_and_swaps(tmp_path):
    requests = inputs(tmp_path)
    assert len(requests) == 36

    def respond(route, body):
        assert "hidden" not in str(body) and "ours" not in str(body)
        assert body["temperature"] == 0 and body["max_tokens"] == 1
        parts = body["messages"][0]["content"]
        assert len(parts) == 4 and parts[-1]["type"] == "text"
        c, a, b = [base64.b64decode(part["input_audio"]["data"])[-1] for part in parts[:-1]]
        assert c == 0
        assert (a, b) in [(1, 2), (2, 1), (2, 2)]
        letter = "T" if a == b else ("A" if a == 1 else "B")
        return {"choices": [{"message": {"content": letter}}]}

    judges = [mock_judge(key, respond) for key in MODELS]
    plan = {"judges": {key: {"model": "test"} for key in MODELS}}
    assert check_run(tmp_path, plan, requests) == []
    run_panel(judges, [], requests, output_path=tmp_path / "duels.jsonl")
    rows = check_run(tmp_path, plan, requests)
    result = report(rows)
    assert result["n_controls"] == 24 and result["n_ordered_duels"] == 48
    assert result["a2s"]["panel_win_rate"]["ours"]["mean"] == 1
    for diag in result["diagnostics"].values():
        assert diag["order_consistency_including_ties"] == 1
        assert diag["identical_controls"]["tie_rate"] == 1
        assert diag["first_slot_rate_among_decisive"] == 0.5
    with pytest.raises(ValueError):
        check_run(tmp_path, {**plan, "changed": True}, requests)
    with pytest.raises(ValueError):
        check_run(tmp_path, plan, requests[:-1])
    with pytest.raises(ValueError):
        report([r for r in rows if not (r["system_id"] != CONTROL and not r["system_first"])])


@pytest.mark.parametrize("letter, consistency, first_slot", [("A", 0, 1), ("B", 0, 0), ("T", 1, None)])
def test_position_bias_is_not_agreement(tmp_path, letter, consistency, first_slot):
    def respond(route, body):
        return {"choices": [{"message": {"content": letter}}]}

    judges = [mock_judge(key, respond) for key in MODELS]
    result = report(run_panel(judges, [], inputs(tmp_path)))
    assert result["s2a"]["panel_win_rate"]["ours"]["mean"] == 0.5
    for diag in result["diagnostics"].values():
        assert diag["order_consistency_including_ties"] == consistency
        assert diag["first_slot_rate_among_decisive"] == first_slot
        assert diag["identical_controls"]["tie_rate"] == (letter == "T")
        assert diag["order_consistency_decisive_only"] == (None if letter == "T" else 0)


def test_invalid_verdict_retried_and_no_replay(tmp_path):
    calls = []

    def respond(route, body):
        calls.append(1)
        return {"choices": [{"message": {"content": "T" if len(calls) > 1 else "bad"}}]}

    path = tmp_path / "duels.jsonl"
    requests = inputs(tmp_path)[:1]
    judge = mock_judge("qwen25", respond)
    for expected in ["failed", "scored", "scored"]:
        assert run_panel([judge], [], requests, output_path=path)[0]["status"] == expected
    assert len(calls) == 2


def test_full_manifest_checks_and_resumption_without_server(tmp_path, monkeypatch):
    for d in ("a2s", "s2a"):
        folder = tmp_path / d
        folder.mkdir()
        audio, manifests = {}, {}

        def wav(name, i):
            path = folder / f"{name}_{i}.wav"
            path.write_bytes(b"RIFF0000WAVE" + name.encode())
            audio[str(path.resolve())] = duels.sha256(path)
            return str(path)

        for system in ("one", "two", "three", "four"):
            manifest = folder / f"{system}.jsonl"
            manifest.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "sample_id": str(i),
                            "source": {"audio_file": wav("ambient", i), "speech_file": wav("speech", i)},
                            "output_file": wav(system, i),
                            "study": "pilot",
                        }
                    )
                    for i in range(6)
                )
            )
            manifests[system] = manifest
        duels.write_json(
            folder / "run.json",
            {
                "direction": d,
                "mode": "judges",
                "study": "pilot",
                "wav_sha256": audio,
                "systems": manifests,
                "manifest_sha256": {k: duels.sha256(p) for k, p in manifests.items()},
            },
        )
    for _, model in MODELS.values():
        for name in (model + "-Q4_K_M.gguf", f"mmproj-{model}-Q8_0.gguf"):
            (tmp_path / name).write_bytes(b"placeholder")
    out = tmp_path / "test_output"
    argv = [
        "duels",
        "--panel",
        str(tmp_path),
        "--models",
        str(tmp_path),
        "--server",
        str(manifest),
        "--device",
        "fake",
        "--out",
        str(out),
    ]
    calls = []

    def mock_server(binary, model, projector, *, judge_id, family, **kwargs):
        calls.append(judge_id)
        return nullcontext(
            SimpleNamespace(
                judge_id=judge_id,
                family=family,
                model=model.name,
                request=lambda *_: {"choices": [{"message": {"content": "A"}}]},
            )
        )

    monkeypatch.setattr(duels, "local_server", mock_server)
    monkeypatch.setattr(sys, "argv", argv + ["--dry-run"])
    duels.main()
    assert not calls and not out.exists()
    monkeypatch.setattr(sys, "argv", argv)
    duels.main()
    duels.main()
    assert calls == list(MODELS)
    result = json.loads((out / "summary.json").read_text())
    assert result["n_ordered_duels"] == 192 and result["n_controls"] == 24
    (tmp_path / "a2s" / "one_0.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Audio differs"):
        duels.main()
