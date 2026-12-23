import torch
import torch.nn.functional as F
from torch import nn

from cosynth.data.manifests import write_jsonl
from cosynth.pipelines.a2s import (
    SYSTEM_PROMPT,
    AmbienceIndex,
    AmbienceToSpeech,
    build_messages,
    clean_utterance,
)
from cosynth.pipelines.speakers import load_voice_bank


def small_index():
    embeddings = torch.eye(4)
    rows = {f"id{i}": {"audio_cap": f"sound {i}", "speech_text": f"said {i}"} for i in range(4)}
    return AmbienceIndex([f"id{i}" for i in range(4)], embeddings, rows)


def test_index_returns_closest_clips_and_can_exclude_one():
    index = small_index()
    query = torch.tensor([[1.0, 0.5, 0.0, 0.0]])
    assert [n.sample_id for n in index.search(query, k=2)[0]] == ["id0", "id1"]
    assert [n.sample_id for n in index.search(query, k=2, exclude=["id0"])[0]] == ["id1", "id2"]
    neighbor = index.search(query, k=1)[0][0]
    assert (neighbor.caption, neighbor.utterance) == ("sound 0", "said 0")


def test_messages_use_the_cascade_system_prompt_and_show_neighbors():
    neighbors = small_index().search(torch.tensor([[0.0, 1.0, 0.0, 0.0]]), k=2)[0]
    messages = build_messages(neighbors)
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert 'Sounds: sound 1 | Said: "said 1"' in messages[1]["content"]
    assert "Do not copy the examples" in messages[1]["content"]


def test_clean_utterance_keeps_only_the_spoken_line():
    assert (
        clean_utterance('  "Grab the umbrella, it\'s pouring!"\n\nNote: rain')
        == "Grab the umbrella, it's pouring!"
    )
    assert clean_utterance("“Hold on,   I'm coming.”") == "Hold on, I'm coming."
    assert clean_utterance("") == ""


class LengthJudge(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def score(self, speech, ambience):
        return speech[:, 0]


def test_pipeline_writes_speaks_and_keeps_the_best_candidate():
    calls = {}

    def write(conversations, n):
        calls["conversations"] = len(conversations)
        return [[f"line {b}-{k}" + "!" * k for k in range(n)] for b in range(len(conversations))]

    def speak(texts, voices):
        calls["voices"] = voices
        return [torch.full((24000,), float(len(text))) for text in texts]

    def encode_speech(waves):
        assert all(len(w) == 16000 for w in waves)
        return torch.stack([w[:2] for w in waves]), ["heard"] * len(waves)

    generate = AmbienceToSpeech(
        small_index(), write, speak, encode_speech, 24000, LengthJudge(), k_neighbors=2, n_candidates=3
    )
    results = generate(F.normalize(torch.rand(2, 4), dim=-1), voices=[7, 30])
    assert calls == {"conversations": 2, "voices": [7, 7, 7, 30, 30, 30]}
    assert [r.chosen for r in results] == [2, 2]
    assert results[1].best_text == "line 1-2!!"
    assert len(results[0].neighbors) == 2 and len(results[0].waveforms) == 3


def test_writing_then_speaking_matches_one_pass():
    def write(conversations, n):
        return [[f"line {b}-{k}" + "!" * k for k in range(n)] for b in range(len(conversations))]

    def speak(texts, voices):
        return [torch.full((24000,), float(len(text))) for text in texts]

    def encode_speech(waves):
        return torch.stack([w[:2] for w in waves]), ["heard"] * len(waves)

    ambience = F.normalize(torch.rand(2, 4), dim=-1)
    one_pass = AmbienceToSpeech(
        small_index(), write, speak, encode_speech, 24000, LengthJudge(), k_neighbors=2, n_candidates=3
    )
    expected = one_pass(ambience, voices=[0, 1])
    neighbors, texts = AmbienceToSpeech(
        small_index(), write, None, None, 0, k_neighbors=2, n_candidates=3
    ).write_candidates(ambience)
    speaking = AmbienceToSpeech(
        None, None, speak, encode_speech, 24000, LengthJudge(), k_neighbors=2, n_candidates=3
    )
    results = speaking.speak_candidates(ambience, neighbors, texts, voices=[0, 1])
    assert [r.texts for r in results] == [r.texts for r in expected]
    assert [r.chosen for r in results] == [r.chosen for r in expected]
    assert [[n.sample_id for n in r.neighbors] for r in results] == [
        [n.sample_id for n in r.neighbors] for r in expected
    ]
    spoken = AmbienceToSpeech(None, None, speak, None, 24000, k_neighbors=2, n_candidates=3).speak_texts(
        texts, voices=[0, 1]
    )
    judging = AmbienceToSpeech(
        None, None, None, encode_speech, 24000, LengthJudge(), k_neighbors=2, n_candidates=3
    )
    judged = judging.judge_candidates(ambience, neighbors, texts, spoken)
    assert [r.chosen for r in judged] == [r.chosen for r in expected]
    assert all(torch.equal(a, b) for r, e in zip(judged, expected) for a, b in zip(r.waveforms, e.waveforms))


def test_voice_bank_reads_reference_text_from_the_split(tmp_path):
    split = tmp_path / "train.jsonl"
    write_jsonl(
        [
            {"speech_file": "speech/a.wav", "speech_text": " Hello there "},
            {"speech_file": "speech/b.wav", "speech_text": "Bye"},
        ],
        split,
    )
    voices = load_voice_bank(["b", "a"], split, tmp_path / "speech")
    assert voices == [
        (str(tmp_path / "speech" / "b.wav"), "Bye"),
        (str(tmp_path / "speech" / "a.wav"), "Hello there"),
    ]
