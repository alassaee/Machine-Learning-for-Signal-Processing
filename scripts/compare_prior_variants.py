"""CPU pilot on cached S2A train/validation vectors only. No synthesis, test data or network."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cosynth.config import load_config
from cosynth.data.pairs import PairEmbeddings
from cosynth.eval.retrieval import ranks, recall_at_k
from cosynth.models.prior import load_prior

ROOT = Path(__file__).resolve().parents[1]

N = 4


def metrics(samples, target):
    """As in prior_metrics, excluding the separate distance-to-training-bank diagnostic."""
    if samples.ndim != 3 or samples.shape[1] != N or samples[:, 0].shape != target.shape:
        raise ValueError("Expected four vectors per validation input")
    if not torch.allclose(samples.norm(dim=-1), torch.ones_like(samples[..., 0]), atol=1e-5):
        raise ValueError("Expected unit vectors")
    cosine = (samples * F.normalize(target, dim=-1)[:, None]).sum(-1)
    distances = 1 - samples @ samples.transpose(1, 2)
    off_diag = distances[:, ~torch.eye(N, dtype=torch.bool)]
    return {
        "cos_mean": cosine.mean().item(),
        "cos_best_of_n": cosine.max(dim=1).values.mean().item(),
        **recall_at_k(samples[:, 0], target),
        "diversity": max(0.0, off_diag.mean().item()),
    }


def fixed(vector):
    return vector[:, None].expand(-1, N, -1)


def paired_delta(pred, baseline, target, seed=42):
    """Percentile CIs over query IDs, conditional on a fixed validation retrieval bank."""
    normalized = F.normalize(target, dim=-1)
    cosine = ((pred - baseline) * normalized).sum(-1)
    recall = (ranks(pred, target) <= 10).float() - (ranks(baseline, target) <= 10).float()
    values = torch.stack([cosine, recall], dim=1)
    generator = torch.Generator().manual_seed(seed)
    draws = torch.cat(
        [
            values[torch.randint(len(values), (100, len(values)), generator=generator)].mean(1)
            for _ in range(100)
        ]
    )
    lo, hi = draws.quantile(torch.tensor([0.025, 0.975]), dim=0)
    return {
        key: {"delta": values[:, j].mean().item(), "ci95": [lo[j].item(), hi[j].item()]}
        for j, key in enumerate(("cos_mean", "R@10"))
    }


def neighbors(keys, values, queries, k=16, temperature=0.07):
    """Retrieve four neighbors and a single predicted direction from the weighted top k."""
    if k < N or temperature <= 0:
        raise ValueError("Use at least four neighbors and a positive temperature")
    indices, averages = [], []
    for block in queries.split(128):
        similarities, idx = (block @ keys.T).topk(k)
        weights = (similarities / temperature).softmax(-1)
        averages.append(F.normalize((values[idx] * weights[:, :, None]).sum(1), dim=-1))
        indices.append(idx[:, :N])
    return values[torch.cat(indices)], torch.cat(averages)


def ridge(keys, values, queries, alpha=1.0):
    """L2-regularized linear map with an unpenalized intercept."""
    if alpha <= 0:
        raise ValueError("Positive ridge penalty required")
    x_mean, y_mean = keys.mean(0), values.mean(0)
    gram = keys.T @ keys - len(keys) * torch.outer(x_mean, x_mean)
    gram.diagonal().add_(alpha)
    rhs = keys.T @ values - len(keys) * torch.outer(x_mean, y_mean)
    coef = torch.linalg.solve(gram, rhs)
    return F.normalize((queries - x_mean) @ coef + y_mean, dim=-1)


def check_splits(train, val):
    for split in (train, val):
        if (
            len(set(split.sample_ids)) != len(split)
            or len(split.speech) != len(split)
            or len(split.ambience) != len(split)
        ):
            raise ValueError("Duplicate IDs or mismatched lengths")
    if set(train.sample_ids).intersection(val.sample_ids):
        raise ValueError("Training and validation IDs overlap")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--skip-flow", action="store_true", help="Run deterministic methods and nearest neighbors only"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/local_pilot/prior_val/metrics.json")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cfg = load_config("prior")
    train, val = PairEmbeddings.load(cfg.data.train), PairEmbeddings.load(cfg.data.val)
    check_splits(train, val)
    folder = Path(cfg.paths.outputs) / "priors"
    steps = int(cfg.prior.sample_steps)
    started = time.perf_counter()
    summary = {
        "split": "s2a_val",
        "n_train": len(train),
        "n_val": len(val),
        "n_samples": N,
        "seed": args.seed,
        "space": "AudioLDM CLAP vectors, before audio rendering",
        "flow_steps": steps,
        "recall": "first prediction among all validation targets",
        "checkpoint_folder": str(folder),
        "metrics": {},
    }
    print(f"train={len(train)}, validation={len(val)}, CPU {args.threads} threads", flush=True)

    def record(name, samples):
        result = metrics(samples, val.ambience)
        summary["metrics"][name] = result
        summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(args.output)
        print(name, {k: round(v, 5) for k, v in result.items()}, summary["elapsed_seconds"], flush=True)

    reg = load_prior(folder / "regression/model.pt").sample(val.speech, n_samples=1)
    record("regression", reg.expand(-1, N, -1))
    # Use the same train-only standardization as NearestNeighborPrior, in place on the private CPU copy.
    std, mean = torch.std_mean(train.speech, dim=0)
    std.clamp_min_(1e-6)
    keys = train.speech.sub_(mean).div_(std)
    keys.div_(keys.norm(dim=1, keepdim=True).clamp_min_(1e-12))
    queries = F.normalize((val.speech - mean) / std, dim=-1)
    values = F.normalize(train.ambience, dim=-1)
    nearest, average = neighbors(keys, values, queries)
    record("nearest", nearest)
    record("weighted_knn_k16_t0.07", fixed(average))
    linear = ridge(keys, values, queries)
    record("ridge_alpha1", fixed(linear))
    blend = F.normalize(reg[:, 0] + linear, dim=-1)
    summary["blend_minus_regression_bootstrap10000_seed42_fixed_bank"] = paired_delta(
        blend, reg[:, 0], val.ambience
    )
    record("regression_ridge_50_50", fixed(blend))
    del train, keys, values, queries, nearest, average, linear
    if args.skip_flow:
        return

    flow = load_prior(folder / "flow/model.pt")
    for guidance in (1.0, 2.0):
        generator = torch.Generator().manual_seed(args.seed)
        # Keep the same initial noise for both guidance values.
        draws = torch.cat(
            [
                flow.sample(block, n_samples=N, steps=steps, guidance=guidance, generator=generator)
                for block in val.speech.split(256)
            ]
        )
        record(f"flow_g{guidance:g}", draws)
        if guidance == 1.0:
            record("regression_flow_50_50", F.normalize(reg + draws, dim=-1))
            record("regression_flow_75_25", F.normalize(3 * reg + draws, dim=-1))


if __name__ == "__main__":
    main()
