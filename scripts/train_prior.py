import argparse
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from cosynth.config import load_config
from cosynth.data.loading import load_pair_sets
from cosynth.eval.retrieval import prior_metrics
from cosynth.models.layers import count_parameters
from cosynth.models.prior import NearestNeighborPrior, build_prior
from cosynth.models.training import train


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["nearest", "regression", "flow"], default="flow")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("prior", overrides=args.overrides)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    train_set, val_set = load_pair_sets(cfg, args.synthetic)
    condition_dim, embed_dim = train_set.speech.shape[1], train_set.ambience.shape[1]
    print(
        f"train {len(train_set)}  val {len(val_set)}  speech {condition_dim}  ambience {embed_dim}  device {device}"
    )

    val_speech, val_ambience = val_set.speech.to(device), val_set.ambience.to(device)
    bank = train_set.ambience.to(device)
    sample_options = dict(
        n_samples=cfg.prior.n_samples, steps=cfg.prior.sample_steps, guidance=cfg.prior.guidance
    )

    def evaluate(model) -> dict[str, float]:
        generator = torch.Generator(device).manual_seed(cfg.train.seed)
        options = {**sample_options, "generator": generator} if args.kind == "flow" else sample_options
        return prior_metrics(model.sample(val_speech, **options), val_ambience, bank)

    if args.kind == "nearest":
        model = NearestNeighborPrior(train_set.speech, train_set.ambience).to(device)
        history = [{"epoch": 0, **evaluate(model)}]
        parameters = 0
        print(history[0])
    else:
        model = build_prior(args.kind, condition_dim, embed_dim, cfg.prior)
        parameters = count_parameters(model)
        print(f"{args.kind} prior: {parameters:,} parameters")
        training = cfg.train
        history = train(
            model,
            train_set,
            evaluate=evaluate,
            select_metric=training.select_metric,
            epochs=training.epochs,
            batch_size=training.batch_size,
            lr=training.lr,
            weight_decay=training.weight_decay,
            device=device,
            eval_every=training.eval_every,
            seed=training.seed,
        )

    output = (
        Path(cfg.paths.outputs)
        / "priors"
        / (args.run_name or f"{args.kind}{'_synthetic' if args.synthetic else ''}")
    )
    output.mkdir(parents=True, exist_ok=True)
    if args.kind != "nearest":
        torch.save(
            {
                "kind": args.kind,
                "config": OmegaConf.to_container(cfg.prior),
                "state_dict": model.state_dict(),
            },
            output / "model.pt",
        )
    best = max(history, key=lambda r: r[cfg.train.select_metric])
    summary = {
        "kind": args.kind,
        "synthetic": args.synthetic,
        "parameters": parameters,
        "best": best,
        "history": history,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("best", {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
