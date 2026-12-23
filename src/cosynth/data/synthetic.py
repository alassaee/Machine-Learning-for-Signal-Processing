import torch
import torch.nn.functional as F

from cosynth.data.pairs import PairEmbeddings


def synthetic_pairs(
    n: int,
    *,
    speech_dim: int = 3072,
    embed_dim: int = 512,
    n_scenes: int = 64,
    scenes_per_context: int = 2,
    noise: float = 0.3,
    world_seed: int = 0,
    sample_seed: int = 1,
) -> tuple[PairEmbeddings, torch.Tensor, torch.Tensor]:
    world = torch.Generator().manual_seed(world_seed)
    shared = F.normalize(torch.randn(embed_dim, generator=world), dim=0)
    scenes = F.normalize(
        F.normalize(torch.randn(n_scenes, embed_dim, generator=world), dim=-1) + shared, dim=-1
    )
    contexts = torch.randn(n_scenes // scenes_per_context, speech_dim, generator=world)

    draw = torch.Generator().manual_seed(sample_seed)
    context = torch.randint(len(contexts), (n,), generator=draw)
    scene = context * scenes_per_context + torch.randint(scenes_per_context, (n,), generator=draw)
    ambience = F.normalize(
        scenes[scene] + noise * torch.randn(n, embed_dim, generator=draw) / embed_dim**0.5, dim=-1
    )
    speech = contexts[context] + noise * torch.randn(n, speech_dim, generator=draw)
    sample_ids = [f"synthetic_{sample_seed}_{i}" for i in range(n)]
    return PairEmbeddings(sample_ids, speech, ambience), scene, scenes
