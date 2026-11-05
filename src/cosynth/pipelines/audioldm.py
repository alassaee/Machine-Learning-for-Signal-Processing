import torch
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
