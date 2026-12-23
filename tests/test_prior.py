import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from cosynth.data.synthetic import synthetic_pairs
from cosynth.eval.retrieval import prior_metrics
from cosynth.models.layers import Standardizer
from cosynth.models.prior import FlowPrior, NearestNeighborPrior, RegressionPrior, build_prior
from cosynth.models.training import train

SMALL = dict(speech_dim=32, embed_dim=16, n_scenes=8, scenes_per_context=2, noise=0.3)


def small_sets():
    train_set, _, _ = synthetic_pairs(2000, sample_seed=1, **SMALL)
    val_set, _, _ = synthetic_pairs(300, sample_seed=2, **SMALL)
    return train_set, val_set


def fit(model, train_set, epochs):
    train(
        model,
        train_set,
        evaluate=lambda m: {"done": 0.0},
        select_metric="done",
        epochs=epochs,
        batch_size=256,
        lr=1e-3,
        weight_decay=0.0,
        device="cpu",
        eval_every=epochs,
        log=lambda _: None,
    )


def test_standardizer_round_trip():
    x = torch.randn(100, 8) * 3 + 5
    standardizer = Standardizer(8).fit(x)
    z = standardizer(x)
    assert torch.allclose(z.mean(dim=0), torch.zeros(8), atol=1e-5)
    assert torch.allclose(standardizer.inverse(z), x, atol=1e-4)


def test_samples_are_unit_vectors_with_expected_shape():
    train_set, val_set = small_sets()
    for model in (
        RegressionPrior(32, 16, hidden=32, blocks=1),
        FlowPrior(32, 16, hidden=32, blocks=1, time_dim=16),
    ):
        model.fit_normalizers(train_set.speech, train_set.ambience)
        model.eval()
        samples = model.sample(val_set.speech[:5], n_samples=3)
        assert samples.shape == (5, 3, 16)
        assert torch.allclose(samples.norm(dim=-1), torch.ones(5, 3), atol=1e-5)


def test_nearest_neighbor_returns_training_ambiences():
    train_set, _ = small_sets()
    prior = NearestNeighborPrior(train_set.speech, train_set.ambience)
    samples = prior.sample(train_set.speech[:10], n_samples=1)
    assert torch.allclose(samples[:, 0], F.normalize(train_set.ambience[:10], dim=-1))


def test_build_prior_reads_config():
    cfg = OmegaConf.create(
        {
            "hidden": 32,
            "blocks": 1,
            "time_dim": 16,
            "dropout": 0.0,
            "condition_dropout": 0.0,
            "regression_hidden": 32,
            "regression_blocks": 1,
        }
    )
    assert isinstance(build_prior("flow", 8, 4, cfg), FlowPrior)
    assert isinstance(build_prior("regression", 8, 4, cfg), RegressionPrior)


def test_flow_lands_on_scenes_where_regression_averages():
    torch.manual_seed(0)
    train_set, val_set = small_sets()
    models = {
        "regression": RegressionPrior(32, 16, hidden=128, blocks=2, dropout=0.0),
        "flow": FlowPrior(32, 16, hidden=128, blocks=3, time_dim=32, dropout=0.0, condition_dropout=0.0),
    }
    results = {}
    for kind, model in models.items():
        fit(model, train_set, epochs=60)
        samples = model.sample(val_set.speech, n_samples=4)
        results[kind] = prior_metrics(samples, val_set.ambience, train_set.ambience)
    assert results["flow"]["cos_best_of_n"] > results["regression"]["cos_best_of_n"] + 0.03
    assert results["flow"]["realism"] > results["regression"]["realism"]
