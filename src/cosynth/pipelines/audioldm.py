import os
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AudioLDMPipeline
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

TOKENIZER_PROBE = "a dog barking"
TOKENIZER_PROBE_LENGTH = 5


def load_audioldm(model_id: str, device: str, dtype: torch.dtype = torch.float16) -> AudioLDMPipeline:
    # In offline mode Transformers can miss tokenizer files in a cached subfolder.
    offline = os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "on", "yes"}
    if offline and not Path(model_id).is_dir():
        cached = try_to_load_from_cache(model_id, "model_index.json")
        if isinstance(cached, str):
            model_id = str(Path(cached).parent)
    tokenizer_dir = Path(model_id) / "tokenizer"
    if tokenizer_dir.is_dir():
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", local_files_only=offline)
    if len(tokenizer(TOKENIZER_PROBE)["input_ids"]) != TOKENIZER_PROBE_LENGTH:
        raise RuntimeError(f"tokenizer of {model_id} does not split text into words")
    pipe = AudioLDMPipeline.from_pretrained(
        model_id,
        tokenizer=tokenizer,
        torch_dtype=dtype,
        local_files_only=offline,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def audioldm_renderer(pipe: AudioLDMPipeline, steps: int, guidance: float, seconds: float, batch_size: int):
    def render(vectors: torch.Tensor, seeds: list[int]) -> list[torch.Tensor]:
        waveforms = []
        for start in range(0, len(vectors), batch_size):
            generators = [
                torch.Generator(pipe.device).manual_seed(s) for s in seeds[start : start + batch_size]
            ]
            audios = pipe(
                prompt_embeds=F.normalize(vectors[start : start + batch_size].float(), dim=-1).to(
                    pipe.device
                ),
                num_inference_steps=steps,
                guidance_scale=guidance,
                audio_length_in_s=seconds,
                generator=generators,
            ).audios
            waveforms += [torch.from_numpy(audio).float() for audio in audios]
        return waveforms

    return render
