from cosynth.data.manifests import filter_split, read_jsonl, write_jsonl


def entry(name, split, a2s, s2a):
    return {
        "split": split,
        "audio_file": f"audio/{name}.wav",
        "speech_file": f"speech/{name}.wav",
        "a2s": {"keep": a2s},
        "s2a": {"keep": s2a},
    }


def row(name):
    return {"audio_file": f"audio/{name}.wav", "speech_file": f"speech/{name}.wav"}


def test_filter_split_keeps_direction_and_split():
    ledger = [
        entry("a", "train", True, False),
        entry("b", "train", False, True),
        entry("c", "val", True, True),
    ]
    rows = [row("a"), row("b"), row("c")]
    assert [r["sample_id"] for r in filter_split(rows, ledger, "a2s", "train")] == ["a"]
    assert [r["sample_id"] for r in filter_split(rows, ledger, "s2a", "train")] == ["b"]


def test_filter_split_preserves_row_order():
    ledger = [entry("a", "test", True, True), entry("b", "test", True, True)]
    rows = [row("b"), row("a")]
    assert [r["sample_id"] for r in filter_split(rows, ledger, "a2s", "test")] == ["b", "a"]


def test_jsonl_round_trip(tmp_path):
    rows = [{"speech_text": "Il pleut déjà ?"}]
    path = tmp_path / "nested" / "rows.jsonl"
    write_jsonl(rows, path)
    assert read_jsonl(path) == rows
