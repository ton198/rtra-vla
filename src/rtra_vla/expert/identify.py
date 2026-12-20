"""Excite CARLA vehicles on training roads and identify a differentiable dynamics model.

The model predicts longitudinal acceleration and steering response. Neither target
actions nor validation road observations enter system identification.
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from rtra_vla.sim.carla_world import CarlaWorld

from .controls import DT, LINCOLN, TESLA, pedals

logger = logging.getLogger(__name__)


def _angle(world: CarlaWorld) -> float:
    """Read current yaw radians in the simulator's right-handed steering convention."""
    return math.radians(world.ego.get_transform().rotation.yaw)


def _excite(
    world: CarlaWorld, scene: int, rng: np.random.Generator, episode: int
) -> list[list[float]]:
    """Capture speed and heading responses to random constant-command segments."""
    world.launch_mps = rng.choice([0.0, 4.5, 6.0, 8.0, 11.0, 14.0, 17.0])
    v = world.reset(scene).speed_mps
    yaw = _angle(world)
    previous = accel = steer = 0.0
    change_at = 0
    samples = []
    for t in range(56):
        if t == change_at:
            change_at += int(rng.integers(2, 11))
            effort = (
                rng.uniform(0.35, 1)
                if v < 2.5
                else rng.choice(
                    [rng.uniform(-1, 0), 0.0, rng.uniform(0.1, 1), rng.uniform(0.3, 1)]
                )
            )
            wheel = rng.uniform(-1, 1) * rng.choice([0.0, 0.06, 0.28, 0.65])
        step = world.step(pedals(wheel, effort))
        new_v = step.observation.speed_mps
        angle = _angle(world)
        rotation = math.remainder(angle - yaw, 2 * math.pi)
        samples.append(
            [
                episode,
                float(world.vehicle == LINCOLN),
                v,
                accel,
                previous,
                effort,
                new_v,
                steer,
                wheel,
                rotation,
            ]
        )
        accel = (new_v - v) / DT
        v, previous, yaw, steer = new_v, effort, angle, wheel
        if step.done or world.progress >= 36:
            break
    return samples


def collect(
    port: int, scenes: list[int], trials: int, seed: int, output: Path
) -> np.ndarray:
    """Save float32 [steps,10] transition rows, preserving complete episode IDs."""
    rng = np.random.default_rng(seed)
    samples = []
    for index, vehicle in enumerate((TESLA, LINCOLN)):
        with CarlaWorld(port, DT, None, 20, vehicle=vehicle) as world:
            roads = world.straight_roads(scenes)
            logger.info(
                "identifying %s in %s on roads %s", vehicle, world.map_name, roads
            )
            for i in range(trials):
                samples.extend(
                    _excite(world, scenes[i % len(scenes)], rng, index * trials + i)
                )
    data = np.asarray(samples, dtype=np.float32)
    np.save(output, data, allow_pickle=False)
    return data


def _basis(
    v: Tensor, a: Tensor, previous: Tensor, u: Tensor, lincoln: Tensor
) -> Tensor:
    """Use separate brake, coast and engine terms with velocity and actuator memory."""
    gas, brake = u.relu(), (-u).relu()
    speed = v.clip(0, 20) / 10
    memory = a.clip(-9, 8) / 8
    cols = [
        torch.ones_like(v),
        speed,
        speed**2,
        memory,
        previous,
        gas,
        gas**2,
        brake,
        gas * speed,
        brake * speed,
        gas * previous,
        brake * previous,
        gas * memory,
    ]
    return torch.stack(cols + [x * lincoln for x in cols], dim=-1)


@dataclass(frozen=True)
class Dynamics:
    """Empirical response parameters shared by CPU vectorized imagined trajectories."""

    longitudinal: Tensor
    angular: Tensor

    def acceleration(
        self, v: Tensor, a: Tensor, previous: Tensor, u: Tensor, car: Tensor
    ) -> Tensor:
        """Predict acceleration in m/s² for one signed effort per batch row."""
        return (_basis(v, a, previous, u, car) @ self.longitudinal).clip(-10, 8)

    def rotation(self, v: Tensor, previous: Tensor, steer: Tensor) -> Tensor:
        """Predict yaw change in radians over one 100 ms control interval."""
        x = torch.stack([steer, steer * v / 10, previous, previous * v / 10], dim=-1)
        return (x @ self.angular) * v * DT


def fit(samples: np.ndarray) -> tuple[Dynamics, dict]:
    """Fit regularized least squares on whole episodes and measure held-out prediction error."""
    episode, car, v, a, previous, u, next_v, last_wheel, wheel, turn = torch.from_numpy(
        samples
    ).T
    test = episode.long() % 5 == 4
    train = ~test
    if not test.any() or not train.any():
        raise ValueError("Require training and held-out episodes")

    def solve(x: Tensor, y: Tensor, eligible: Tensor) -> Tensor:
        """Downweight transient drivetrain spikes with iteratively reweighted ridge fits."""
        x, y = x[eligible], y[eligible]
        w = torch.ones_like(y)
        for _ in range(4):
            matrix = x.T * w
            beta = torch.linalg.solve(
                matrix @ x + torch.eye(x.size(1)) * 0.03, matrix @ y
            )
            residual = (x @ beta - y).abs()
            w = (
                residual.median().clamp_min(1e-4) * 2 / residual.clamp_min(1e-4)
            ).clamp_max(1)
        return beta

    long = solve(
        _basis(v, a, previous, u, car),
        ((next_v - v) / DT).clip(-11, 9),
        train & (v > 0.25),
    )
    yaw_basis = torch.stack(
        [wheel, wheel * v / 10, last_wheel, last_wheel * v / 10], dim=-1
    )
    steering = solve(yaw_basis, turn / (DT * v.clamp_min(1)), train & (v > 1))
    model = Dynamics(long, steering)
    estimate = (v + DT * model.acceleration(v, a, previous, u, car)).relu()
    metrics = {
        "train_steps": int(train.sum()),
        "held_out_steps": int(test.sum()),
        "speed_mae_mps": float((estimate - next_v)[test].abs().mean()),
        "coast_baseline_mae_mps": float((v - next_v)[test].abs().mean()),
        "yaw_mae_rad": float(
            (turn - model.rotation(v, last_wheel, wheel))[test].abs().mean()
        ),
        "constant_heading_mae_rad": float(turn[test].abs().mean()),
        "longitudinal": long.tolist(),
        "angular": steering.tolist(),
    }
    return model, metrics
