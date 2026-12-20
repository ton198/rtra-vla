"""Run the privileged planning experiment and select policies on training roads only.

The simulator supplies dynamics and validation. Policy updates use parallel model
rollouts. The VLA imitation runner consumes the selected expert separately.
"""

import logging
import shutil
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean

import torch

from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import save, write_text
from rtra_vla.sim.archives import checkpoint_source
from rtra_vla.sim.carla_world import CarlaWorld
from rtra_vla.sim.config import Pilot
from rtra_vla.sim.record import trial

from .calibrate import Search, refine
from .controls import DT, LINCOLN, TESLA, Controller
from .course import drive, scenario, stress_cases, summary
from .identify import collect, fit
from .imagination import train

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Schedule:
    """Identification budget and parallel policy optimization settings."""

    seed: int
    trials_per_car: int
    updates: int
    batch: int
    horizon: int
    snapshots: int
    curriculum: str
    topic: str

    @classmethod
    def load(cls, path: Path) -> "Schedule":
        """Validate budgets before allocating a run or touching simulation state."""
        with path.open("rb") as f:
            cfg = cls(**tomllib.load(f))
        if any(
            type(v) is not int or v <= 0
            for k, v in vars(cfg).items()
            if k not in ("curriculum", "topic")
        ):
            raise ValueError("Require positive integer training parameters")
        if cfg.trials_per_car < 5 or cfg.updates % cfg.snapshots or cfg.horizon < 8:
            raise ValueError(
                "Require a test split, evenly spaced snapshots and at least 8 steps"
            )
        return cfg


def _selection(world: CarlaWorld, pilot: Pilot, path: Path, output: Path) -> dict:
    """Rank checkpoints by solved training resets, then smoothness and tracking."""
    actor = Controller(path, world.vehicle)
    episodes = []
    for scene in pilot.train_scenes:
        for lesson in pilot.course.lessons:
            episodes.append(
                drive(
                    world, actor, scene, scenario(lesson), pilot.course, output, lesson
                )
            )
    result = summary(episodes, pilot.course)
    result["checkpoint"] = path.name
    result["utility"] = mean(
        10 * r["success"]
        - 20 * (r["collision"] or r["offroad"])
        + r["return"] / r["steps"]
        - 0.6 * r["effort_change"]
        - 0.2 * max(0, r["peak_speed_mps"] - pilot.course.max_speed_mps)
        for r in episodes
    )
    logger.info(
        "selection %s %d/%d utility=%.4f",
        path.name,
        result["successes"],
        len(episodes),
        result["utility"],
    )
    return result


def _evaluate(world: CarlaWorld, pilot: Pilot, checkpoint: Path, output: Path) -> dict:
    """Run fixed gates and additional recovery probes without further optimization."""
    policy = Controller(checkpoint, world.vehicle)
    metrics = {}
    for lesson in pilot.course.lessons:
        case = scenario(lesson)
        rows = [
            drive(world, policy, scene, case, pilot.course, output, lesson)
            for scene in pilot.validation_scenes
        ]
        metrics[case.name] = summary(rows, pilot.course)
    for case in stress_cases():
        rows = [
            drive(world, policy, scene, case, pilot.course, output)
            for scene in pilot.validation_scenes
        ]
        metrics[case.name] = summary(rows, pilot.course)
    for name, m in metrics.items():
        logger.info(
            "held-out %s %s %d/%d peak=%.3f offset=%.3f",
            world.vehicle,
            name,
            m["successes"],
            m["episodes"],
            m["peak_speed_mps"],
            m["mean_offset_m"],
        )
    return metrics


def _report(metrics: dict, run_id: str) -> str:
    """Separate model prediction quality and true held-out simulator behavior."""
    rows = [
        f"# {run_id}",
        "",
        "Privileged CARLA control on Town03, with four held-out starting roads.",
        "The same controller uses route geometry, ego motion and lead vehicle state for both cars.",
        f"Selected {metrics['selected']} on training roads. No camera input or expert actions.",
        "",
        "| Vehicle | Probe | Success | Collision | Departure | Mean peak m/s | Mean offset m |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for vehicle, results in metrics["evaluation"].items():
        for name, m in results.items():
            rows.append(
                f"| {vehicle} | {name} | {m['successes']}/{m['episodes']} | {m['collisions']} | {m['departures']} | {m['peak_speed_mps']:.3f} | {m['mean_offset_m']:.3f} |"
            )
    rows.extend(
        [
            "",
            "Short simulator courses measure basic control only. They are distinct from Bench2Drive.",
            "",
        ]
    )
    return "\n".join(rows)


def _learn(port: int, cfg: Schedule, pilot: Pilot, folder: Path) -> dict:
    """Fit dynamics and choose networks on the designated training roads."""
    weights = folder / "checkpoints"
    artifacts = folder / "artifacts"
    summary_dir = folder / "summary"
    data = collect(
        port,
        pilot.train_scenes,
        cfg.trials_per_car,
        cfg.seed,
        artifacts / "transitions.npy",
    )
    model, stats = fit(data)
    metrics = {"dynamics": stats}
    scores = summary_dir / "metrics.json"
    save(scores, metrics)
    logger.info(
        "model fit %d steps, test MAE %.4f m/s, %.5f rad",
        len(data),
        stats["speed_mae_mps"],
        stats["yaw_mae_rad"],
    )
    metrics["training"] = train(
        model, cfg.updates, cfg.batch, cfg.horizon, cfg.snapshots, weights
    )
    with CarlaWorld(port, DT, None, pilot.timeout) as world:
        choices = [
            _selection(world, pilot, path, artifacts / path.stem)
            for path in sorted(weights.glob("update-*.npz"))
        ]
    metrics["candidates"] = choices
    choice = max(choices, key=lambda m: m["utility"])
    metrics["selected"] = choice["checkpoint"]
    best = weights / "policy.npz"
    shutil.copyfile(weights / choice["checkpoint"], best)
    return metrics


def run(
    root: Path,
    config: Path,
    run_id: str,
    port: int,
    smoke: bool,
    calibration: Path | None = None,
) -> None:
    """Collect fresh state transitions, train, select and archive an independent run."""
    cfg = Schedule.load(config)
    pilot = Pilot.load(Path(cfg.curriculum))
    if pilot.dt != DT or not 1024 <= port <= 65533:
        raise ValueError("Expected a 10 Hz course and a dedicated port")
    if smoke:
        cfg = replace(
            cfg, trials_per_car=8, updates=12, batch=32, horizon=12, snapshots=1
        )
        pilot = replace(pilot, train_scenes=pilot.train_scenes[:1])
    settings = {
        "schedule": asdict(cfg),
        "pilot": asdict(pilot),
        "port": port,
        "smoke": smoke,
    }
    if calibration:
        with calibration.open("rb") as f:
            options = tomllib.load(f)
        if set(options) != {"source", "sha256", "search"}:
            raise ValueError(f"Invalid calibration fields {list(options)}")
        source = checkpoint_source(root, options["source"])
        if sha256(source) != options["sha256"]:
            raise ValueError(f"Policy checksum changed {source}")
        budget = Search(**options["search"])
        if smoke:
            budget = Search(1, 3, 2)
        settings["calibration"] = {**options, "search": asdict(budget)}
    torch.manual_seed(cfg.seed)
    with trial(root, cfg.topic, run_id, settings, cfg.seed) as folder:
        summary_dir = folder / "summary"
        artifacts = folder / "artifacts"
        weights = folder / "checkpoints"
        with CarlaWorld(port, DT, None, pilot.timeout) as world:
            towns = world.straight_roads(pilot.train_scenes)
            held = world.straight_roads(pilot.validation_scenes)
            if (
                world.map_name.split("/")[-1] != pilot.map_name
                or set(towns) & set(held)
                or len(set(held)) != len(held)
            ):
                raise ValueError(
                    "Require isolated straight training roads in the configured town"
                )
            save(
                summary_dir / "environment.json",
                {
                    "carla": world.version,
                    "town": world.map_name,
                    "train": towns,
                    "held": held,
                    "threads": torch.get_num_threads(),
                    "device": "cpu",
                },
            )
        scores = summary_dir / "metrics.json"
        if calibration:
            metrics = refine(port, pilot, source, budget, cfg.seed, folder)
        else:
            metrics = _learn(port, cfg, pilot, folder)
        best = weights / "policy.npz"
        metrics["sha256"] = sha256(best)
        metrics["evaluation"] = {}
        save(scores, metrics)
        for vehicle in (TESLA, LINCOLN):
            with CarlaWorld(port, DT, None, pilot.timeout, vehicle=vehicle) as world:
                metrics["evaluation"][vehicle] = _evaluate(
                    world, pilot, best, artifacts / vehicle
                )
                save(scores, metrics)
        write_text(summary_dir / "report.md", _report(metrics, run_id))
