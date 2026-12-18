"""Deploy a learned CARLA policy with NumPy only, including inside a Python 3.10 evaluator.

Training optimizes the same speed and route features with differentiable rollouts.
Obstacle detection and route selection belong to the calling planner.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np

Scalar = TypeVar("Scalar")
TESLA = "vehicle.tesla.model3"
LINCOLN = "vehicle.lincoln.mkz_2020"
DT = 0.1


def pedals(steer: float, effort: float) -> tuple[float, float, float, float]:
    """Convert two normalized controls into exclusive forward pedals, never reverse."""
    if not (-1 <= steer <= 1 and -1 <= effort <= 1):
        raise ValueError(f"Invalid control {(steer, effort)}")
    return float(steer), float(max(effort, 0)), float(max(-effort, 0)), 0.0


@dataclass(frozen=True)
class Target:
    """Cruise speed, observed longitudinal bumper distance and speed along the route."""

    cruise: float
    gap: float = 100.0
    lead_speed: float = 0.0


@dataclass(frozen=True)
class Alignment:
    """Signed rightward centre error (m), relative path yaw (rad) and curvature (1/m)."""

    right_m: float
    heading: float
    curvature: float


def approach_limit(gap: Scalar, lead: Scalar) -> Scalar:
    """Convert observed range into a speed ceiling with a time gap to a moving leader."""
    free = gap - 2.45 - 0.75 * lead
    return (lead * lead + 9.0 * free.clip(-100, 100)).clip(0.001, 625) ** 0.5


def longitudinal_features(
    speed: Scalar,
    accel: Scalar,
    previous: Scalar,
    target: Scalar,
    gap: Scalar,
    lead: Scalar,
    lincoln: Scalar,
) -> tuple[Scalar, ...]:
    """Produce scalar or parallel tensor features for the learned signed actuator."""
    return (
        ((target - speed) / 3).clip(-2, 2),
        (target / 10).clip(0, 2),
        (speed / 10).clip(0, 2),
        (accel / 8).clip(-1, 1),
        previous,
        ((gap - 2.45 - 0.75 * lead) / 6).clip(-1, 1),
        ((lead - speed) / 7).clip(-1, 1),
        lincoln,
    )


def lateral_features(
    speed: Scalar, right: Scalar, heading: Scalar, curvature: Scalar, previous: Scalar
) -> tuple[Scalar, ...]:
    """Describe a local route in the ego frame with a speed-dependent preview."""
    return (
        right.clip(-4, 4),
        heading.clip(-1.2, 1.2) * 3,
        curvature.clip(-0.25, 0.25) * 4,
        previous,
        (speed / 10).clip(0, 2),
    )


def _mlp(weights: list[np.ndarray], x: np.ndarray) -> float:
    """Run a float32 affine-tanh stack exporting a bounded scalar."""
    for w, b in zip(weights[::2], weights[1::2]):
        x = np.tanh(w @ x + b)
    return float(x.item())


class Controller:
    """Apply neural steering and signed pedal commands with one step of feedback."""

    def __init__(self, checkpoint: Path, vehicle: str) -> None:
        """Load portable numeric weights and reject an unknown vehicle or architecture."""
        if vehicle not in (TESLA, LINCOLN):
            raise ValueError(f"Unsupported vehicle {vehicle}")
        self.lincoln = float(vehicle == LINCOLN)
        with np.load(checkpoint, allow_pickle=False) as saved:
            if saved["version"].item() != 1:
                raise ValueError("Unknown policy format")
            self.speed = [saved[f"speed_{i}"] for i in range(6)]
            self.steer = [saved[f"steer_{i}"] for i in range(6)]
        self.reset()

    def reset(self) -> None:
        """Forget sensor and command history before a different episode."""
        self.velocity = None
        self.effort = 0.0
        self.wheel = 0.0

    def decide(
        self, speed: float, route: Alignment, target: Target
    ) -> tuple[float, float, float, float]:
        """Choose an action without advancing memory until the simulator confirms it."""
        acceleration = 0 if self.velocity is None else (speed - self.velocity) / DT
        values = np.asarray(
            [
                max(speed, 0.0),
                acceleration,
                self.effort,
                max(0, target.gap),
                max(target.lead_speed, 0),
                self.lincoln,
            ],
            dtype=np.float32,
        )
        v, a, effort, gap, lead, lincoln = values
        limit = np.minimum(target.cruise, approach_limit(gap, lead))
        longitudinal = np.asarray(
            longitudinal_features(v, a, effort, limit, gap, lead, lincoln),
            dtype=np.float32,
        )
        right, heading, curvature = np.asarray(
            [route.right_m, route.heading, route.curvature]
        )
        lateral = np.asarray(
            lateral_features(v, right, heading, curvature, self.wheel), dtype=np.float32
        )
        reflected = lateral * np.array([-1, -1, -1, -1, 1], dtype=np.float32)
        steer = (_mlp(self.steer, lateral) - _mlp(self.steer, reflected)) * 0.5
        return pedals(steer, _mlp(self.speed, longitudinal))

    def confirm(
        self, speed_before: float, action: tuple[float, float, float, float]
    ) -> None:
        """Commit pre-tick speed and the command actually applied over the last interval."""
        if not math.isfinite(speed_before):
            raise ValueError("Invalid speed")
        self.velocity = speed_before
        self.wheel = action[0]
        self.effort = action[1] - action[2]
