"""Read camera dimensions and action interface widths independently of training recipes."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """Frame count, RGB resolution and hidden widths of the action MLPs."""

    frames: int
    width: int
    height: int
    head_width: int
    embedding_width: int

    @classmethod
    def load(cls, path: Path) -> "ModelConfig":
        """Require a history slot, positive integer dimensions and native patch alignment."""
        with path.open("rb") as stream:
            config = cls(**tomllib.load(stream))
        if any(type(n) is not int or n < 1 for n in vars(config).values()):
            raise ValueError("Expected positive integer model dimensions")
        if config.frames < 2 or config.width % 32 or config.height % 32:
            raise ValueError(
                "Require at least two frames and 32-aligned RGB dimensions"
            )
        return config
