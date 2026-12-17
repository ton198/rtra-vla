"""Single SFT experiment configuration. The entry point selects the storage root."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """All adjustable training parameters come from one committed TOML configuration."""

    datasets: list[str]
    seed: int
    validation_clips: int
    frames: int
    width: int
    height: int
    rank: int
    alpha: int
    head_width: int
    embedding_width: int
    batch_size: int
    eval_batch_size: int
    accumulate: int
    epochs: int
    lr: float
    action_lr: float
    warmup: float
    clip_norm: float
    log_steps: int
    prompt: str

    @classmethod
    def load(cls, path: Path) -> "Config":
        """Reject unknown keys and invalid geometry or optimization parameters."""
        with path.open("rb") as stream:
            cfg = cls(**tomllib.load(stream))
        for key, value in vars(cfg).items():
            if cls.__annotations__[key] is int and (
                type(value) is not int or value < int(key != "seed")
            ):
                raise ValueError(f"Invalid {key}")
        if (
            cfg.width % 32
            or cfg.height % 32
            or not cfg.prompt.strip()
            or not cfg.datasets
        ):
            raise ValueError("Require 32-aligned images, a prompt and releases")
        if not 0 <= cfg.warmup < 1 or not all(
            math.isfinite(v) and v > 0 for v in (cfg.lr, cfg.action_lr, cfg.clip_norm)
        ):
            raise ValueError("Invalid optimizer settings")
        return cfg
