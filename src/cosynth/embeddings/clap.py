import torch
import torch.nn.functional as F
import torchaudio
from transformers import AutoTokenizer, ClapFeatureExtractor, ClapModel

CLAP_SAMPLE_RATE = 48000
CLAP_WINDOW_SECONDS = 10


def pooled(output) -> torch.Tensor:
    features = output if torch.is_tensor(output) else output.pooler_output
    return F.normalize(features, dim=-1)


class ClapEmbedder:
    def __init__(self, model_id: str, device: str = "cuda"):
        self.device = device
        self.model, info = ClapModel.from_pretrained(model_id, output_loading_info=True)
        missing = [key for key in info["missing_keys"] if "position_ids" not in key]
        if missing:
            raise RuntimeError(f"CLAP weights missing from {model_id}: {missing[:5]}")
        self.model.eval().to(device)
        self.feature_extractor = ClapFeatureExtractor.from_pretrained(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

    @torch.inference_mode()
    def embed_audio(self, waveforms: list[torch.Tensor], sample_rate: int) -> torch.Tensor:
        max_samples = CLAP_SAMPLE_RATE * CLAP_WINDOW_SECONDS
        clips = [
            torchaudio.functional.resample(waveform.float(), sample_rate, CLAP_SAMPLE_RATE)[:max_samples]
            .cpu()
            .numpy()
            for waveform in waveforms
        ]
        inputs = self.feature_extractor(clips, sampling_rate=CLAP_SAMPLE_RATE, return_tensors="pt")
        return pooled(self.model.get_audio_features(**inputs.to(self.device)))

    @torch.inference_mode()
    def embed_text(self, texts: list[str]) -> torch.Tensor:
        inputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        return pooled(self.model.get_text_features(**inputs.to(self.device)))
