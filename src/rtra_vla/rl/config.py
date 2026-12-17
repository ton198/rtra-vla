"""Validate joint optimization parameters. SFT supplies geometry, seed and gradient limit."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """One arm's effective rollout schedule and loss coefficients."""

    sft_checkpoint: str
    sft_sha256: str
    sigma: list[float]
    reverse_cost: float
    gamma: float
    trajectories: int
    candidates: int
    temperature: float
    top_p: float
    clip: float
    epsilon: float
    lr: float
    action_lr: float
    action_weight: float
    text_kl: float
    action_kl: float
    windows: int
    microbatch: int
    epochs: int
    batches: int
    validate_every: int

    @classmethod
    def load(cls, path: Path, gamma: float) -> "Settings":
        """Read shared parameters with an explicit discount for the comparison."""
        with path.open("rb") as stream:
            return cls(**tomllib.load(stream), gamma=gamma)

    def __post_init__(self) -> None:
        """Require finite rates, meaningful groups and full vocabulary sampling."""
        for k, v in vars(self).items():
            if self.__annotations__[k] is int and (type(v) is not int or v < 1):
                raise ValueError(f"Invalid {k}")
            if self.__annotations__[k] is float and (
                type(v) not in (int, float) or not math.isfinite(v) or v < 0
            ):
                raise ValueError(f"Invalid {k}")
        if len(self.sigma) != 3 or not all(
            math.isfinite(x) and x > 0 for x in self.sigma
        ):
            raise ValueError("Require three positive standard deviations")
        if (
            min(self.trajectories, self.candidates) < 2
            or self.gamma > 1
            or self.top_p != 1
        ):
            raise ValueError("Invalid group size, discount or top_p")
        if (
            self.clip >= 1
            or min(self.temperature, self.epsilon, self.lr, self.action_lr, self.clip)
            <= 0
        ):
            raise ValueError("Invalid temperature, learning rate, epsilon or clip")
