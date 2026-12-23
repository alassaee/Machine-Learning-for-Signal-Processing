from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class PairEmbeddings:
    sample_ids: list[str]
    speech: torch.Tensor
    ambience: torch.Tensor

    def __len__(self) -> int:
        return len(self.sample_ids)

    def subset(self, indices: torch.Tensor | list[int]) -> "PairEmbeddings":
        indices = torch.as_tensor(indices, dtype=torch.long)
        return PairEmbeddings(
            [self.sample_ids[i] for i in indices.tolist()], self.speech[indices], self.ambience[indices]
        )

    def select(self, sample_ids: list[str]) -> "PairEmbeddings":
        positions = {sample_id: i for i, sample_id in enumerate(self.sample_ids)}
        missing = [sample_id for sample_id in sample_ids if sample_id not in positions]
        if missing:
            raise KeyError(f"{len(missing)} sample ids not found, for example {missing[:3]}")
        return self.subset([positions[sample_id] for sample_id in sample_ids])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"sample_ids": self.sample_ids, "speech": self.speech, "ambience": self.ambience}, path)

    @classmethod
    def load(cls, path: str | Path) -> "PairEmbeddings":
        data = torch.load(path, map_location="cpu", weights_only=True)
        return cls(data["sample_ids"], data["speech"], data["ambience"])
