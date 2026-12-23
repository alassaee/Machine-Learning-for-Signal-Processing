import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

WHISPER_SAMPLE_RATE = 16000
FRAMES_PER_SECOND = 50


def masked_mean_std(states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    mask = (torch.arange(states.shape[1], device=states.device)[None] < lengths[:, None]).unsqueeze(-1)
    count = lengths.clamp_min(1).to(states.dtype)[:, None]
    mean = (states * mask).sum(dim=1) / count
    variance = (((states - mean[:, None]) ** 2) * mask).sum(dim=1) / count
    return torch.cat([mean, variance.sqrt()], dim=-1)


class WhisperSpeechEncoder:
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        language: str = "en",
        max_new_tokens: int = 128,
    ):
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dtype).eval().to(device)
        self.device = device
        self.dtype = dtype
        self.language = language
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def __call__(self, waveforms: list[torch.Tensor]) -> tuple[torch.Tensor, list[str]]:
        inputs = self.processor.feature_extractor(
            [w.numpy() for w in waveforms], sampling_rate=WHISPER_SAMPLE_RATE, return_tensors="pt"
        )
        features = inputs.input_features.to(self.device, self.dtype)
        states = self.model.model.encoder(features).last_hidden_state.float()
        seconds = torch.tensor([len(w) / WHISPER_SAMPLE_RATE for w in waveforms], device=states.device)
        lengths = (seconds * FRAMES_PER_SECOND).ceil().long().clamp(1, states.shape[1])
        tokens = self.model.generate(
            features, language=self.language, task="transcribe", max_new_tokens=self.max_new_tokens
        )
        texts = [
            text.strip() for text in self.processor.tokenizer.batch_decode(tokens, skip_special_tokens=True)
        ]
        return masked_mean_std(states, lengths).cpu(), texts
