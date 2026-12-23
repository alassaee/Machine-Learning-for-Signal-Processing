import hashlib
import sys
import urllib.request
from pathlib import Path

import torch
from transformers import AutoTokenizer, ClapConfig, ClapFeatureExtractor, ClapModel

from cosynth.config import load_config
from cosynth.embeddings.clap_conversion import convert_clap_state_dict

IGNORED_MISSING_KEYS = ("position_ids", "token_type_ids", "relative_position_index", "num_batches_tracked")


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    cfg = load_config()
    checkpoint = Path(cfg.paths.cache) / "audioldm" / "audioldm-full-s-v2.ckpt"
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(cfg.audioldm_checkpoint.url, checkpoint)
    if md5_of(checkpoint) != cfg.audioldm_checkpoint.md5:
        print(f"checksum mismatch for {checkpoint}")
        return 1

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    converted = convert_clap_state_dict(payload["state_dict"])
    print(f"CLAP tensors in checkpoint: {len(converted)}")

    model = ClapModel(ClapConfig.from_pretrained(cfg.models.clap_laion))
    missing, unexpected = model.load_state_dict(converted, strict=False)
    blocking = [key for key in missing if not any(part in key for part in IGNORED_MISSING_KEYS)]
    print(f"missing: {len(missing)}, blocking: {len(blocking)}, unexpected: {len(unexpected)}")
    print(f"unexpected: {sorted(unexpected)}")
    if blocking:
        print(f"blocking sample: {blocking[:20]}")
        return 1

    output = Path(cfg.paths.clap_audioldm)
    model.save_pretrained(output)
    ClapFeatureExtractor.from_pretrained(cfg.models.clap_laion).save_pretrained(output)
    AutoTokenizer.from_pretrained(cfg.models.clap_laion).save_pretrained(output)
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
