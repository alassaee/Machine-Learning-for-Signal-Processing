import re

import torch

CHECKPOINT_PREFIX = "cond_stage_model.model."
# Adapted from huggingface/transformers, src/transformers/models/clap/convert_clap_original_pytorch_to_hf.py
# (Apache License 2.0).
KEY_REPLACEMENTS = {
    "text_branch": "text_model",
    "audio_branch": "audio_model.audio_encoder",
    "attn": "attention.self",
    "self.proj": "output.dense",
    "attention.self_mask": "attn_mask",
    "mlp.fc1": "intermediate.dense",
    "mlp.fc2": "output.dense",
    "norm1": "layernorm_before",
    "norm2": "layernorm_after",
    "bn0": "batch_norm",
}
SEQUENTIAL_PATTERN = re.compile(r".*sequential\.(\d+).*")
PROJECTION_PATTERN = re.compile(r".*_projection\.(\d+).*")


def rename_key(key: str) -> str:
    for old, new in KEY_REPLACEMENTS.items():
        key = key.replace(old, new)
    sequential = SEQUENTIAL_PATTERN.match(key)
    projection = PROJECTION_PATTERN.match(key)
    if sequential:
        index = int(sequential.group(1))
        return key.replace(f"sequential.{index}.", f"layers.{index // 3}.linear.")
    if projection:
        index = int(projection.group(1))
        return key.replace(f"_projection.{index}.", f"_projection.linear{1 if index == 0 else 2}.")
    return key


def convert_clap_state_dict(checkpoint_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted = {}
    for key, value in checkpoint_state.items():
        if not key.startswith(CHECKPOINT_PREFIX):
            continue
        name = rename_key(key.removeprefix(CHECKPOINT_PREFIX))
        if "qkv" in name:
            query, keys, values = value.chunk(3, dim=0)
            converted[name.replace("qkv", "query")] = query
            converted[name.replace("qkv", "key")] = keys
            converted[name.replace("qkv", "value")] = values
        else:
            converted[name] = value
    return converted
