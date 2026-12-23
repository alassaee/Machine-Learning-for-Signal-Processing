import torch
import torch.nn.functional as F


def ranks(queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Rank each query's matching row, counting only strictly closer keys ahead."""
    similarity = F.normalize(queries, dim=-1) @ F.normalize(keys, dim=-1).T
    return (similarity > similarity.diagonal().unsqueeze(1)).sum(dim=1) + 1


def recall_at_k(queries: torch.Tensor, keys: torch.Tensor, ks: tuple[int, ...] = (1, 10)) -> dict[str, float]:
    rank = ranks(queries, keys)
    return {f"R@{k}": (rank <= k).float().mean().item() for k in ks}


def recall_among_candidates(
    queries: torch.Tensor, keys: torch.Tensor, k: int = 10, n_candidates: int = 100, seed: int = 0
) -> float:
    queries, keys = F.normalize(queries, dim=-1), F.normalize(keys, dim=-1)
    generator = torch.Generator().manual_seed(seed)
    hits = 0
    for i in range(len(keys)):
        others = torch.randperm(len(keys) - 1, generator=generator)[: n_candidates - 1]
        others = (others + (others >= i).long()).to(keys.device)
        similarity = queries[i] @ torch.cat([keys[i : i + 1], keys[others]]).T
        hits += int((similarity > similarity[0]).sum().item() < k)
    return hits / len(keys)


def nearest_cosine(vectors: torch.Tensor, bank: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    bank = F.normalize(bank, dim=-1)
    vectors = F.normalize(vectors, dim=-1)
    return torch.cat(
        [(vectors[i : i + chunk] @ bank.T).max(dim=1).values for i in range(0, len(vectors), chunk)]
    )


def prior_metrics(samples: torch.Tensor, targets: torch.Tensor, bank: torch.Tensor) -> dict[str, float]:
    """Use the first draw for recall and all draws for similarity and diversity."""
    targets = F.normalize(targets, dim=-1)
    cosine = (samples * targets[:, None]).sum(dim=-1)
    metrics = {
        "cos_mean": cosine.mean().item(),
        "cos_best_of_n": cosine.max(dim=1).values.mean().item(),
        **recall_at_k(samples[:, 0], targets),
        "realism": nearest_cosine(samples.flatten(0, 1), bank).mean().item(),
    }
    n = samples.shape[1]
    if n > 1:
        pairwise = samples @ samples.transpose(1, 2)
        off_diagonal = (pairwise.sum(dim=(1, 2)) - n) / (n * (n - 1))
        metrics["diversity"] = (1 - off_diagonal).mean().item()
    return metrics
