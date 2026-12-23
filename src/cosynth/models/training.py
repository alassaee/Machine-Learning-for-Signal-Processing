import copy
import math
from collections.abc import Callable

import torch
from torch import nn

from cosynth.data.pairs import PairEmbeddings


def train(
    model: nn.Module,
    train_set: PairEmbeddings,
    *,
    evaluate: Callable[[nn.Module], dict[str, float]],
    select_metric: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: str,
    eval_every: int = 1,
    seed: int = 0,
    batch_extras: Callable[[torch.Tensor], dict] | None = None,
    log: Callable[[str], None] = print,
) -> list[dict]:
    torch.manual_seed(seed)
    model.fit_normalizers(train_set.speech, train_set.ambience)
    model.to(device)
    speech, ambience = train_set.speech.to(device), train_set.ambience.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs * math.ceil(len(train_set) / batch_size)
    )
    history, best_value, best_state = [], -math.inf, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(train_set), device=device).split(batch_size):
            extras = batch_extras(batch) if batch_extras else {}
            loss = model.loss(speech[batch], ambience[batch], **extras)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(batch)
        if epoch % eval_every and epoch != epochs:
            continue
        model.eval()
        record = {"epoch": epoch, "loss": total / len(train_set), **evaluate(model)}
        history.append(record)
        log("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
        if record[select_metric] > best_value:
            best_value, best_state = record[select_metric], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return history
