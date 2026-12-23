import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, ClapTextModelWithProjection

from cosynth.config import load_config
from cosynth.data.manifests import read_jsonl
from cosynth.embeddings.clap import ClapEmbedder


def compare_weights(audioldm_state: dict, other_state: dict) -> tuple[int, int, int]:
    shared = identical = 0
    for name, tensor in audioldm_state.items():
        other = other_state.get(name)
        if other is None or other.shape != tensor.shape:
            continue
        shared += 1
        identical += torch.equal(tensor.cpu(), other.cpu())
    return len(audioldm_state), shared, identical


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-captions", type=int, default=64)
    parser.add_argument("--clap", default=None)
    args = parser.parse_args()

    cfg = load_config()
    device = cfg.device if torch.cuda.is_available() else "cpu"
    rows = read_jsonl(Path(cfg.paths.data) / "manifests" / "s2a" / "val.jsonl")
    captions = [row["audio_cap"] for row in rows[: args.n_captions]]

    audioldm_tokenizer = AutoTokenizer.from_pretrained(cfg.models.audioldm, subfolder="tokenizer")
    audioldm_text = (
        ClapTextModelWithProjection.from_pretrained(cfg.models.audioldm, subfolder="text_encoder")
        .eval()
        .to(device)
    )
    other = ClapEmbedder(args.clap or cfg.models.clap_laion, device)

    total, shared, identical = compare_weights(audioldm_text.state_dict(), other.model.state_dict())
    print(f"text tower tensors: {total}, same name and shape: {shared}, identical: {identical}")

    inputs = audioldm_tokenizer(captions, padding=True, truncation=True, return_tensors="pt").to(device)
    audioldm_vectors = F.normalize(audioldm_text(**inputs).text_embeds, dim=-1)
    other_vectors = other.embed_text(captions)

    same_sentence = (audioldm_vectors * other_vectors).sum(dim=-1)
    print(f"cosine, same sentence: mean {same_sentence.mean():.4f}, min {same_sentence.min():.4f}")

    upper = torch.triu_indices(len(captions), len(captions), offset=1)
    audioldm_geometry = (audioldm_vectors @ audioldm_vectors.T)[upper[0], upper[1]]
    other_geometry = (other_vectors @ other_vectors.T)[upper[0], upper[1]]
    correlation = torch.corrcoef(torch.stack([audioldm_geometry, other_geometry]))[0, 1]
    print(f"correlation of pairwise similarities: {correlation:.4f}")

    same_space = same_sentence.min() > 0.999
    print(f"verdict: {'same CLAP space' if same_space else 'different CLAP weights'}")
    return 0 if same_space else 1


if __name__ == "__main__":
    sys.exit(main())
