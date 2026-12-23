import re
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torchaudio

SYSTEM_PROMPT = (
    "Generate only natural spoken words. Never provide explanations, reasoning, stage directions, sound "
    "effects, audio descriptions, or presentation-style openings."
)
USER_TEMPLATE = (
    "Here are recordings that sound like the scene, each with what someone said in it:\n{examples}\n\n"
    "Write a new short natural speech transcript that could realistically be spoken in a scene that sounds like "
    "these. Do not copy the examples. Return only the spoken words. Do not include reasoning, explanations, stage "
    "directions, sound effects, audio descriptions, follow-up questions, or presentation-style openings."
)
SPEECH_SAMPLE_RATE = 16000

Writer = Callable[[list[list[dict]], int], list[list[str]]]
Speaker = Callable[[list[str], list[int]], list[torch.Tensor]]
SpeechEncoder = Callable[[list[torch.Tensor]], tuple[torch.Tensor, list[str]]]


@dataclass
class Neighbor:
    sample_id: str
    caption: str
    utterance: str
    similarity: float


class AmbienceIndex:
    def __init__(self, sample_ids: list[str], embeddings: torch.Tensor, rows: dict[str, dict]):
        self.sample_ids = sample_ids
        self.positions = {sample_id: i for i, sample_id in enumerate(sample_ids)}
        self.keys = F.normalize(embeddings.float(), dim=-1)
        self.rows = rows

    def to(self, device: str | torch.device) -> "AmbienceIndex":
        self.keys = self.keys.to(device)
        return self

    @torch.no_grad()
    def search(self, queries: torch.Tensor, k: int, exclude: list[str] | None = None) -> list[list[Neighbor]]:
        similarity = F.normalize(queries.float(), dim=-1).to(self.keys.device) @ self.keys.T
        for i, sample_id in enumerate(exclude or []):
            if sample_id in self.positions:
                similarity[i, self.positions[sample_id]] = -torch.inf
        top = similarity.topk(k, dim=1)
        return [
            [
                Neighbor(
                    self.sample_ids[j],
                    self.rows[self.sample_ids[j]]["audio_cap"],
                    self.rows[self.sample_ids[j]]["speech_text"],
                    score,
                )
                for score, j in zip(scores, indices)
            ]
            for scores, indices in zip(top.values.tolist(), top.indices.tolist())
        ]


def build_messages(neighbors: list[Neighbor]) -> list[dict]:
    examples = "\n".join(f'- Sounds: {n.caption} | Said: "{n.utterance}"' for n in neighbors)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(examples=examples)},
    ]


def clean_utterance(text: str) -> str:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    return re.sub(r"\s+", " ", first.strip().strip('"“”').strip())


@dataclass
class SpeechGeneration:
    texts: list[str]
    waveforms: list[torch.Tensor]
    transcripts: list[str]
    scores: torch.Tensor
    chosen: int
    neighbors: list[Neighbor]

    @property
    def best_text(self) -> str:
        return self.texts[self.chosen]

    @property
    def best_waveform(self) -> torch.Tensor:
        return self.waveforms[self.chosen]


class AmbienceToSpeech:
    def __init__(
        self,
        index: AmbienceIndex | None,
        write: Writer | None,
        speak: Speaker | None,
        encode_speech: SpeechEncoder | None,
        speech_sample_rate: int,
        compat=None,
        k_neighbors: int = 5,
        n_candidates: int = 4,
    ):
        self.index = index
        self.write = write
        self.speak = speak
        self.encode_speech = encode_speech
        self.speech_sample_rate = speech_sample_rate
        self.compat = compat
        self.k_neighbors = k_neighbors
        self.n_candidates = n_candidates

    @torch.no_grad()
    def __call__(
        self, ambience: torch.Tensor, voices: list[int], exclude: list[str] | None = None
    ) -> list[SpeechGeneration]:
        neighbors, texts = self.write_candidates(ambience, exclude)
        return self.speak_candidates(ambience, neighbors, texts, voices)

    @torch.no_grad()
    def write_candidates(
        self, ambience: torch.Tensor, exclude: list[str] | None = None
    ) -> tuple[list[list[Neighbor]], list[list[str]]]:
        neighbors = self.index.search(ambience, self.k_neighbors, exclude)
        return neighbors, self.write([build_messages(group) for group in neighbors], self.n_candidates)

    @torch.no_grad()
    def speak_candidates(
        self,
        ambience: torch.Tensor,
        neighbors: list[list[Neighbor]],
        texts: list[list[str]],
        voices: list[int],
    ) -> list[SpeechGeneration]:
        return self.judge_candidates(ambience, neighbors, texts, self.speak_texts(texts, voices))

    def speak_texts(self, texts: list[list[str]], voices: list[int]) -> list[list[torch.Tensor]]:
        count = self.n_candidates
        utterances = [text for group in texts for text in group]
        voice_ids = [voice for voice in voices for _ in range(count)]
        waveforms = self.speak(utterances, voice_ids)
        return [waveforms[i * count : (i + 1) * count] for i in range(len(texts))]

    @torch.no_grad()
    def judge_candidates(
        self,
        ambience: torch.Tensor,
        neighbors: list[list[Neighbor]],
        texts: list[list[str]],
        spoken: list[list[torch.Tensor]],
    ) -> list[SpeechGeneration]:
        count = self.n_candidates
        waveforms = [waveform for group in spoken for waveform in group]
        encoder_input = waveforms.copy()
        if self.speech_sample_rate != SPEECH_SAMPLE_RATE:
            encoder_input = [
                torchaudio.functional.resample(waveform, self.speech_sample_rate, SPEECH_SAMPLE_RATE)
                for waveform in waveforms
            ]
        features, transcripts = self.encode_speech(encoder_input)
        if self.compat is None:
            scores = torch.zeros(len(texts), count)
        else:
            device = next(self.compat.parameters()).device
            repeated = ambience.repeat_interleave(count, dim=0).to(device)
            scores = self.compat.score(features.to(device), repeated).view(len(texts), count).cpu()
        chosen = scores.argmax(dim=1).tolist()
        generations = []
        for i, group in enumerate(texts):
            candidates = slice(i * count, (i + 1) * count)
            generations.append(
                SpeechGeneration(
                    texts=group,
                    waveforms=waveforms[candidates],
                    transcripts=transcripts[candidates],
                    scores=scores[i],
                    chosen=chosen[i],
                    neighbors=neighbors[i],
                )
            )
        return generations
