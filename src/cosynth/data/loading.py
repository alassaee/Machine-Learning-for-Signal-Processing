from cosynth.data.pairs import PairEmbeddings
from cosynth.data.synthetic import synthetic_pairs


def load_pair_sets(cfg, synthetic: bool) -> tuple[PairEmbeddings, PairEmbeddings]:
    if not synthetic:
        return PairEmbeddings.load(cfg.data.train), PairEmbeddings.load(cfg.data.val)
    s = cfg.synthetic
    options = dict(
        speech_dim=s.speech_dim,
        embed_dim=s.embed_dim,
        n_scenes=s.n_scenes,
        scenes_per_context=s.scenes_per_context,
        noise=s.noise,
        world_seed=s.world_seed,
    )
    train_set, _, _ = synthetic_pairs(s.n_train, sample_seed=1, **options)
    val_set, _, _ = synthetic_pairs(s.n_val, sample_seed=2, **options)
    return train_set, val_set
