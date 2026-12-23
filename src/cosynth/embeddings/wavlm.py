import torch
from transformers import AutoFeatureExtractor, WavLMModel

from cosynth.embeddings.whisper import masked_mean_std

WAVLM_SAMPLE_RATE = 16000


class WavLMSpeechEncoder:
    def __init__(self, model_id: str, device: str = "cuda", dtype: torch.dtype = torch.float16):
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = WavLMModel.from_pretrained(model_id, dtype=dtype).eval().to(device)
        self.device = device
        self.dtype = dtype

    @torch.inference_mode()
    def __call__(
        self, waveforms: list[torch.Tensor], *, pad_to_multiple_of: int | None = None
    ) -> tuple[torch.Tensor, list[str]]:
        inputs = self.feature_extractor(
            [w.numpy() for w in waveforms],
            sampling_rate=WAVLM_SAMPLE_RATE,
            padding=True,
            pad_to_multiple_of=pad_to_multiple_of,
            return_attention_mask=True,
            return_tensors="pt",
        )
        mask = inputs["attention_mask"].to(self.device)
        states = self.model(
            inputs["input_values"].to(self.device, self.dtype), attention_mask=mask
        ).last_hidden_state.float()
        lengths = self.model._get_feat_extract_output_lengths(mask.sum(dim=1)).clamp(1, states.shape[1])
        return masked_mean_std(states, lengths).cpu(), [""] * len(waveforms)
