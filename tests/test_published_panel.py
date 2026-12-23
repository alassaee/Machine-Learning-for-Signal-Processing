import json
from pathlib import Path

import pytest

from scripts.analyze_audio_panel import DATA, PLAN, compare
from scripts.replay_audio_panel import build_tasks


@pytest.mark.parametrize("direction", ["a2s", "s2a"])
def test_published_agreement(direction):
    reference = json.loads((DATA / "accord.json").read_text(encoding="utf-8"))[direction]
    actual = compare(direction)
    for judge, scores in reference["spearman"].items():
        assert actual["spearman"][judge] == pytest.approx(scores)
    assert actual["context"] == reference["context"]
    dashboard = (DATA.parent / "bilan.html").read_text(encoding="utf-8")
    data = json.loads(dashboard.split('id="numbers" type="application/json">')[1].split("</script>")[0])
    displayed = data["human"][direction]["correlations"]
    for judge, scores in actual["spearman"].items():
        key = "panel" if judge == "panel_2" else judge
        assert scores["overall"] == pytest.approx(displayed[key])


def test_frozen_requests_cover_listening_study():
    paths = {name: Path(name) for name in PLAN["files"]}
    used = set()
    for direction, cases in PLAN["cases"].items():
        for group, size in [("notes", 150), ("controles", 6)]:
            tasks = build_tasks(direction, group, paths)
            assert len(tasks) == size
            assert {t.sample_id for t in tasks} == set(cases)
            for task in tasks:
                used.update(clip.path for clip in task.prompt.clips)
    assert used == set(paths.values())
    assert len(used) == 72


def test_readme_rounds_full_precision_correlations():
    agreement = json.loads((DATA / "accord.json").read_text(encoding="utf-8"))
    readme = (DATA / "README.md").read_text(encoding="utf-8")
    labels = {
        "qwen25": "Qwen2.5-Omni 3B",
        "voxtral": "Voxtral Mini 3B",
        "gemma4": "Gemma 4 E2B",
        "panel_2": "Qwen et Voxtral",
        "panel_3": "Les trois juges",
    }
    for judge, label in labels.items():
        values = [agreement[d]["spearman"][judge]["overall"] for d in ("a2s", "s2a")]
        cells = [f"{x:.3f}".replace(".", ",").replace("-", "−") for x in values]
        assert f"| {label} | {cells[0]} | {cells[1]} |" in readme
