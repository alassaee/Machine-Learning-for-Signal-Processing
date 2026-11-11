import argparse
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from cosynth.config import load_config
from cosynth.data.loading import load_pair_sets
from cosynth.models.compat import CompatibilityModel, compat_metrics, hard_negative_indices
from cosynth.models.layers import count_parameters
from cosynth.models.training import train


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config("compat", overrides=args.overrides)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    train_set, val_set = load_pair_sets(cfg, args.synthetic)
    print(f"train {len(train_set)}  val {len(val_set)}  device {device}")

    c = cfg.compat
    model = CompatibilityModel(train_set.speech.shape[1], train_set.ambience.shape[1], c.hidden, c.output_dim, c.dropout, c.temperature)
    print(f"compatibility model: {count_parameters(model):,} parameters")

    ambience = train_set.ambience.to(device)
    negatives = hard_negative_indices(ambience, c.hard_negatives, c.max_negative_similarity) if c.hard_negatives else None
    val_speech, val_ambience = val_set.speech.to(device), val_set.ambience.to(device)

    def batch_extras(batch: torch.Tensor) -> dict:
        return {"hard_negatives": ambience[negatives[batch]]} if negatives is not None else {}

    t = cfg.train
    history = train(
        model,
        train_set,
        evaluate=lambda m: compat_metrics(m, val_speech, val_ambience),
        select_metric=t.select_metric,
        epochs=t.epochs,
        batch_size=t.batch_size,
        lr=t.lr,
        weight_decay=t.weight_decay,
        device=device,
        eval_every=t.eval_every,
        seed=t.seed,
        batch_extras=batch_extras,
    )
    model.fit_calibration(val_speech, val_ambience)
    with torch.no_grad():
        matched = model.score(val_speech, val_ambience).mean().item()
        mismatched = model.score(val_speech, val_ambience.roll(1, dims=0)).mean().item()
    print(f"calibrated score: matched {matched:.3f}  mismatched {mismatched:.3f}")

    output = Path(cfg.paths.outputs) / "compat" / (args.run_name or f"f{'_synthetic' if args.synthetic else ''}")
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"config": OmegaConf.to_container(c), "state_dict": model.state_dict()}, output / "model.pt")
    best = max(history, key=lambda r: r[t.select_metric])
    summary = {
        "synthetic": args.synthetic,
        "parameters": count_parameters(model),
        "best": best,
        "score_matched": matched,
        "score_mismatched": mismatched,
        "history": history,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("best", {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
