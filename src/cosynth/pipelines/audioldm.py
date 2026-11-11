import torch
import torch.nn.functional as F
from diffusers import AudioLDMPipeline
from transformers import AutoTokenizer

TOKENIZER_PROBE = "a dog barking"
TOKENIZER_PROBE_LENGTH = 5


def load_audioldm(model_id: str, device: str, dtype: torch.dtype = torch.float16) -> AudioLDMPipeline:
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    if len(tokenizer(TOKENIZER_PROBE)["input_ids"]) != TOKENIZER_PROBE_LENGTH:
        raise RuntimeError(f"tokenizer of {model_id} does not split text into words")
    pipe = AudioLDMPipeline.from_pretrained(model_id, tokenizer=tokenizer, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def audioldm_renderer(pipe: AudioLDMPipeline, steps: int, guidance: float, seconds: float, batch_size: int):
    def render(vectors: torch.Tensor, seeds: list[int]) -> list[torch.Tensor]:
        waveforms = []
        for start in range(0, len(vectors), batch_size):
            generators = [torch.Generator(pipe.device).manual_seed(s) for s in seeds[start : start + batch_size]]
            audios = pipe(
                prompt_embeds=F.normalize(vectors[start : start + batch_size].float(), dim=-1).to(pipe.device),
                num_inference_steps=steps,
                guidance_scale=guidance,
                audio_length_in_s=seconds,
                generator=generators,
            ).audios
            waveforms += [torch.from_numpy(audio).float() for audio in audios]
        return waveforms

    return render
