"""Optimize two small neural actors through a fitted, randomized CARLA dynamics model.

The objectives use forward progress, trajectory tracking and braking margin. No
expert actions are provided. A separate runner measures performance in CARLA.
"""

import logging
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .controls import DT, approach_limit, lateral_features, longitudinal_features
from .identify import Dynamics

logger = logging.getLogger(__name__)


def _actor(features: int) -> nn.Sequential:
    """Start a bounded MLP near neutral to avoid saturation in the first rollout."""
    actor = nn.Sequential(
        nn.Linear(features, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 1),
        nn.Tanh(),
    )
    nn.init.uniform_(actor[-2].weight, -0.02, 0.02)
    nn.init.zeros_(actor[-2].bias)
    return actor


def _speed_loss(
    policy: nn.Module, model: Dynamics, n: int, steps: int, obstacles: bool
) -> Tensor:
    """Learn speed keeping, following, and stable stops through batched imagined traces."""
    car = torch.randint(2, (n,)).float()
    cruise = torch.rand(n) * 10 + 3
    v = torch.rand(n) * 13
    lead = torch.rand(n) * 9
    lead = torch.where(torch.rand(n) < 0.6, 0.0, lead)
    gap = torch.rand(n) * 16 + 2 + torch.relu(v.square() - lead.square()) / 14
    free = torch.rand(n) < (0.32 if obstacles else 1.0)
    lead = torch.where(free, 0.0, lead)
    gap = torch.where(free, 100.0, gap)
    # Keep short courses and launches represented after moving to the harder tasks.
    start = torch.rand(n) < 0.25
    gap = torch.where(start & ~free, 7.5 + torch.rand(n) * 4, gap)
    v = torch.where(start, 2 + torch.randn(n) * 0.2, v)
    cruise = torch.where(start, 5.0, cruise)
    lead = torch.where(start, 0.0, lead)
    last = torch.zeros_like(v)
    a = torch.zeros_like(v)
    grip = 0.82 + 0.36 * torch.rand(n)
    slope = torch.randn(n) * 0.45
    slowdown = torch.where(torch.rand(n) < 0.3, torch.rand(n) * 5, 0.0)
    loss = torch.zeros(n)
    for t in range(steps):
        target = torch.minimum(cruise, approach_limit(gap, lead))
        x = torch.stack(
            longitudinal_features(v, a, last, target, gap, lead, car), dim=-1
        )
        u = policy(x).squeeze(-1)
        a = model.acceleration(v, a, last, u, car) * grip + slope
        # At rest the gearbox can't generate negative road speed in forward gear.
        next_v = (v + DT * a).relu()
        dist = DT * (v + next_v) * 0.5
        gap = gap + lead * DT - dist
        if t >= steps // 3:
            lead = (lead - DT * slowdown).relu()
        tracking = ((next_v - target).square() + 0.25).sqrt() - 0.5
        safety = (1.5 + 0.32 * next_v - gap).relu()
        stopped = (target < 0.15).float()
        settle = stopped * (next_v + 0.15 * (u + 0.15).relu())
        cost = (
            tracking
            + 1.4 * safety
            + 0.48 * (u - last).square()
            + 0.015 * u.square()
            + 0.55 * settle
            - 0.06 * dist
        )
        loss = loss + cost
        a = (next_v - v) / DT
        last, v = u, next_v
    return loss.mean() / steps


def _steer_loss(policy: nn.Module, model: Dynamics, n: int, steps: int) -> Tensor:
    """Minimize path, heading and command differences on random local circular arcs."""
    speed = 1 + 14 * torch.rand(n)
    grip = 0.83 + 0.34 * torch.rand(n)
    arm = 0.75 + 0.8 * torch.rand(n)
    right = 0.75 * torch.randn(n)
    heading = 0.14 * torch.randn(n)
    curve = (torch.rand(n) * 2 - 1) * torch.minimum(
        12 / (speed.square() + 1), torch.full_like(speed, 0.14)
    )
    previous = torch.zeros_like(right)
    loss = torch.zeros_like(right)
    reflect = torch.tensor([-1, -1, -1, -1, 1])
    for _ in range(steps):
        x = torch.stack(
            lateral_features(speed, right, heading, curve, previous), dim=-1
        )
        wheel = (policy(x) - policy(x * reflect)).squeeze(-1) * 0.5
        yaw = model.rotation(speed, previous, wheel) * grip
        ds = speed * DT
        right = right + ds * torch.sin(heading) - arm * yaw
        heading = heading + ds * curve - yaw
        loss = loss + (
            right.square()
            + 6 * heading.square()
            + 0.5 * (wheel - previous).square()
            + 0.06 * wheel.square()
        )
        previous = wheel
    return loss.mean() / steps


def train(
    model: Dynamics,
    updates: int,
    batch: int,
    horizon: int,
    snapshots: int,
    output: Path,
) -> list[dict]:
    """Backpropagate through short trajectories and export float32 arrays for CPU inference."""
    speed, steer = _actor(8), _actor(5)
    params = [*speed.parameters(), *steer.parameters()]
    opt = torch.optim.AdamW(params, lr=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=0.0004)
    history = []
    for step in range(updates):
        opt.zero_grad(set_to_none=True)
        # Start with short straight-line rollouts to avoid exploding yaw gradients.
        count = min(horizon, 8 + int(min(1.0, 3 * step / updates) * horizon))
        speed_loss = _speed_loss(speed, model, batch, count, step >= updates // 6)
        steer_loss = _steer_loss(steer, model, batch, count)
        (speed_loss + steer_loss).backward()
        for actor in (speed, steer):
            torch.nn.utils.clip_grad_norm_(
                actor.parameters(), 1, error_if_nonfinite=True
            )
        opt.step()
        schedule.step()
        if step % max(1, updates // 10) == 0 or step == updates - 1:
            row = {
                "update": step + 1,
                "horizon": count,
                "speed_cost": speed_loss.item(),
                "steering_cost": steer_loss.item(),
            }
            logger.info("imagination %s", row)
            history.append(row)
        if (step + 1) % (updates // snapshots) == 0:
            _export(speed, steer, output / f"update-{step + 1}.npz")
    return history


def _export(speed: nn.Module, steer: nn.Module, output: Path) -> None:
    """Store policy parameters without pickle or any framework runtime dependency."""
    arrays = {
        f"{name}_{i}": p.detach().numpy()
        for name, net in (("speed", speed), ("steer", steer))
        for i, p in enumerate(net.parameters())
    }
    np.savez(output, version=1, **arrays)
