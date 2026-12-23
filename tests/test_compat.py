import torch
import torch.nn.functional as F

from cosynth.data.synthetic import synthetic_pairs
from cosynth.models.compat import CompatibilityModel, compat_metrics, hard_negative_indices
from cosynth.models.training import train

SMALL = dict(speech_dim=32, embed_dim=16, n_scenes=8, scenes_per_context=2, noise=0.3)


def test_hard_negatives_exclude_self_and_near_duplicates():
    torch.manual_seed(0)
    ambience = F.normalize(torch.randn(50, 16), dim=-1)
    ambience[1] = ambience[0]
    indices = hard_negative_indices(ambience, k=5, max_similarity=0.95, chunk=16)
    assert indices.shape == (50, 5)
    assert not (indices == torch.arange(50)[:, None]).any()
    assert 1 not in indices[0].tolist()
    assert 0 not in indices[1].tolist()


def test_compat_learns_and_scores_in_unit_interval():
    torch.manual_seed(0)
    train_set, _, _ = synthetic_pairs(2000, sample_seed=1, **SMALL)
    val_set, _, _ = synthetic_pairs(300, sample_seed=2, **SMALL)
    model = CompatibilityModel(32, 16, hidden=64, output_dim=32, dropout=0.0)
    negatives = hard_negative_indices(train_set.ambience, k=2)
    history = train(
        model,
        train_set,
        evaluate=lambda m: compat_metrics(m, val_set.speech, val_set.ambience),
        select_metric="R@10_of_100",
        epochs=20,
        batch_size=256,
        lr=1e-3,
        weight_decay=0.0,
        device="cpu",
        eval_every=20,
        batch_extras=lambda batch: {"hard_negatives": train_set.ambience[negatives[batch]]},
        log=lambda _: None,
    )
    assert history[-1]["R@10_of_100"] > 0.3
    assert history[-1]["cos_matched"] > history[-1]["cos_mismatched"]
    model.fit_calibration(val_set.speech, val_set.ambience)
    with torch.no_grad():
        matched = model.score(val_set.speech, val_set.ambience)
        mismatched = model.score(val_set.speech, val_set.ambience.roll(1, dims=0))
    assert ((matched >= 0) & (matched <= 1)).all()
    assert matched.mean() > mismatched.mean()
