"""Observation and transition contract for one fixed-step driving environment."""

from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from rtra_vla.data.schema import Action


@dataclass(frozen=True)
class Observation:
    """Only camera RGB and signed m/s are exposed to the policy."""

    image: Image.Image
    speed_mps: float
    frame: int


@dataclass(frozen=True)
class Transition:
    """One executed command. Terminal observations are never used for another decision."""

    observation: Observation
    executed: Action
    progress_m: float
    offset_m: float
    collision: bool
    offroad: bool
    clearance_m: float | None

    @property
    def done(self) -> bool:
        """End the episode at the first collision or lane departure."""
        return self.collision or self.offroad


class Simulator(Protocol):
    """Only step advances the world after reset has supplied the initial observation."""

    def reset(self, seed: int) -> Observation:
        """Recreate the specified initial scene and clear the previous episode."""
        ...

    def step(self, command: Action) -> Transition:
        """Advance exactly one control interval and return the applied controls."""
        ...
