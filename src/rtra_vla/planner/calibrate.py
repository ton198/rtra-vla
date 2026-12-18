"""Refine a small actuator adapter by cross-entropy search in live CARLA.

No plans, distances or weights from held-out roads are used to update the adapter.
"""

import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean

import numpy as np

from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import save
from rtra_vla.rl.carla_experiment import Pilot
from rtra_vla.sim.carla_world import CarlaWorld

from .controls import DT, LINCOLN, TESLA, Calibration, Controller
from .course import Case, drive, scenario, stress_cases

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Search:
    """An equal number of episodes per candidate and matched scenes within generations."""

    generations: int
    population: int
    elite: int

    def __post_init__(self) -> None:
        """Require multiple elites and a nonempty search budget."""
        if any(type(v) is not int for v in vars(self).values()) or not (
            self.generations > 0 and self.population > self.elite >= 2
        ):
            raise ValueError("Invalid search budget")


def _fitness(
    world: CarlaWorld, actor: Controller, scene: int, pilot: Pilot, output: Path
) -> dict:
    """Score every proposal on basic control, response to braking and faster cruising."""
    course = pilot.course
    rows = [
        drive(world, actor, scene, scenario(lesson), course, output, lesson)
        for lesson in course.lessons
    ]
    for case in stress_cases():
        rows.append(drive(world, actor, scene, case, course, output))
    fast = replace(course, target_mps=9, max_speed_mps=11)
    rows.append(drive(world, actor, scene, Case("faster", 40), fast, output))
    cost = mean(r["effort_change"] for r in rows)
    solved = sum(r["success"] for r in rows)
    unsafe = sum(r["offroad"] or r["collision"] for r in rows)
    quality = mean(r["return"] / r["steps"] for r in rows)
    score = solved - 4 * unsafe + quality - 2 * cost
    return {
        "scene": scene,
        "fitness": score,
        "successes": solved,
        "effort_change": cost,
        "settings": asdict(actor.calibration),
        "episodes": rows,
    }


def _search(
    world: CarlaWorld,
    pilot: Pilot,
    source: Path,
    budget: Search,
    rng: np.random.Generator,
    directory: Path,
) -> tuple[Calibration, list[dict]]:
    """Mix a fraction of the elites' mean and variance into each sampling distribution."""
    actor = Controller(source, world.vehicle)
    bounds = np.array(
        [[0.38, 1], [0.0, 0.85], [0.28, 1.12], [-0.1, 0.4], [-0.6, 1.2], [-0.1, 0.6]]
    )
    center = bounds.mean(axis=1)
    spread = np.ptp(bounds, axis=1) * 0.32
    incumbent = actor.calibration
    log = []
    for g in range(budget.generations):
        scene = pilot.train_scenes[g % len(pilot.train_scenes)]
        samples = rng.normal(center, spread, (budget.population, len(center))).clip(
            *bounds.T
        )
        samples[0] = list(asdict(incumbent).values())
        samples[1] = center
        rows = []
        for i, sample in enumerate(samples):
            actor.calibration = Calibration(*sample.tolist())
            rows.append(
                _fitness(world, actor, scene, pilot, directory / f"g{g}-candidate{i}")
            )
        indices = np.argsort([-r["fitness"] for r in rows])[: budget.elite]
        best = rows[indices[0]]
        elite = samples[indices]
        center = 0.2 * center + 0.8 * elite.mean(axis=0)
        spread = np.maximum(
            np.ptp(bounds, axis=1) * 0.04, 0.75 * elite.std(axis=0) + 0.25 * spread
        )
        incumbent = Calibration(**best["settings"])
        log.append(
            {
                "generation": g,
                "best": best,
                "initial": rows[0],
                "mean": center.tolist(),
                "std": spread.tolist(),
            }
        )
        save(directory / f"generation-{g}.json", rows)
        logger.info(
            "%s generation %d solved %d/%d changes %.3f score %.3f",
            world.vehicle,
            g,
            best["successes"],
            len(best["episodes"]),
            best["effort_change"],
            best["fitness"],
        )
    return incumbent, log


def refine(
    port: int, pilot: Pilot, source: Path, budget: Search, seed: int, folder: Path
) -> dict:
    """Tune one adapter per drivetrain, keeping the two original neural networks fixed."""
    rng = np.random.default_rng(seed)
    with np.load(source, allow_pickle=False) as saved:
        weights = dict(saved)
    metrics = {}
    for vehicle in (TESLA, LINCOLN):
        with CarlaWorld(port, DT, None, pilot.timeout, vehicle=vehicle) as world:
            gains, log = _search(
                world,
                pilot,
                source,
                budget,
                rng,
                folder / "artifacts" / f"search-{vehicle}",
            )
        weights[vehicle] = np.asarray(list(asdict(gains).values()))
        metrics[vehicle] = log
        save(folder / "summary" / "search.json", metrics)
    weights["version"] = 2
    np.savez(folder / "checkpoints" / "policy.npz", **weights)
    return {"selected": "online actuator calibration", "source_sha256": sha256(source)}
