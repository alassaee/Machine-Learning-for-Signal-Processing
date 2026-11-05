import torch

from cosynth.embeddings.clap_conversion import CHECKPOINT_PREFIX, convert_clap_state_dict, rename_key


def test_rename_key_maps_branches_and_layers():
    assert rename_key("audio_branch.layers.0.blocks.1.norm1.weight") == (
        "audio_model.audio_encoder.layers.0.blocks.1.layernorm_before.weight"
    )
    assert rename_key("audio_branch.layers.0.blocks.1.attn.proj.weight") == (
        "audio_model.audio_encoder.layers.0.blocks.1.attention.output.dense.weight"
    )
    assert rename_key("audio_branch.layers.0.blocks.1.mlp.fc2.bias") == (
        "audio_model.audio_encoder.layers.0.blocks.1.output.dense.bias"
    )
    assert rename_key("audio_branch.bn0.weight") == "audio_model.audio_encoder.batch_norm.weight"
    assert rename_key("text_branch.pooler.dense.weight") == "text_model.pooler.dense.weight"


def test_rename_key_maps_projections():
    assert rename_key("audio_projection.0.weight") == "audio_projection.linear1.weight"
    assert rename_key("text_projection.2.bias") == "text_projection.linear2.bias"


def test_convert_ignores_other_modules_and_splits_qkv():
    qkv = torch.arange(6.0).reshape(6, 1)
    state = {
        "model.diffusion_model.input.weight": torch.zeros(1),
        f"{CHECKPOINT_PREFIX}audio_branch.layers.0.blocks.0.attn.qkv.weight": qkv,
    }
    converted = convert_clap_state_dict(state)
    prefix = "audio_model.audio_encoder.layers.0.blocks.0.attention.self"
    assert set(converted) == {f"{prefix}.query.weight", f"{prefix}.key.weight", f"{prefix}.value.weight"}
    assert converted[f"{prefix}.query.weight"].tolist() == [[0.0], [1.0]]
    assert converted[f"{prefix}.value.weight"].tolist() == [[4.0], [5.0]]
