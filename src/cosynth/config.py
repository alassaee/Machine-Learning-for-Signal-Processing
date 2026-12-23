from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _resolve(file: str | Path) -> Path:
    path = Path(file)
    return path if path.suffix else CONFIG_DIR / f"{path}.yaml"


def load_config(*files: str | Path, overrides: Sequence[str] = ()) -> DictConfig:
    load_dotenv(CONFIG_DIR.parent / ".env", override=False, encoding="utf-8-sig")
    configs = [OmegaConf.load(CONFIG_DIR / "base.yaml")]
    configs += [OmegaConf.load(_resolve(file)) for file in files]
    configs.append(OmegaConf.from_dotlist(list(overrides)))
    return OmegaConf.merge(*configs)
