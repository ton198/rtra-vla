"""Run online aggregation of a privileged CARLA teacher's labels into a 003-A student.

The action adapter alone is trained. Checkpoint selection uses matched training
resets. The held-out roads never contribute examples or update the policy.
"""

import logging
import os
import shutil
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import save, write_text
from rtra_vla.planner.controls import DT, TESLA, Controller
from rtra_vla.planner.course import ranking, syllabus
from rtra_vla.planner.record import trial
from rtra_vla.rl.carla_experiment import ActorSource, Pilot
from rtra_vla.sim.carla_world import CarlaWorld

from .student import ActionAdapter
from .training import Camera, Classroom, Replay

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Schedule:
    """Shared actor, teacher identity, mixing schedule and per-round budget."""

    pilot: str
    teacher: str
    sha256: str
    seed: int
    batch: int
    learning_rate: float
    updates: int
    teacher_probability: list[float]
    selection_roads: int
    advanced: bool
    initial_student: str | None = None
    initial_sha256: str | None = None

    def __post_init__(self) -> None:
        """Reject invalid budgets, nonmonotone mixing and ambiguous lesson switches."""
        if any(
            type(k) is not int or k < 1
            for k in (self.seed, self.batch, self.updates, self.selection_roads)
        ):
            raise ValueError("Invalid integer budget")
        if (self.initial_student is None) != (self.initial_sha256 is None):
            raise ValueError("Pin both the starting student and its checksum")
        p = self.teacher_probability
        if not p or not all(0 <= x <= 1 for x in p) or p != sorted(p, reverse=True):
            raise ValueError("Teacher probability must decrease through the rounds")
        if type(self.advanced) is not bool or not 0 < self.learning_rate < 0.1:
            raise ValueError("Invalid learning rate or stage")


def restore_student(
    student: ActionAdapter,
    checkpoint: Path,
    checksum: str,
    actor_sha256: str,
    teacher_sha256: str,
) -> None:
    """Warm start only the camera head, verifying the frozen actor and label source."""
    if sha256(checkpoint) != checksum:
        raise ValueError(f"Wrong initial student checksum at {checkpoint}")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if data["actor_sha256"] != actor_sha256 or data["teacher_sha256"] != teacher_sha256:
        raise ValueError("Initial student was trained with a different base or teacher")
    student.load_state_dict(data["weights"], strict=True)


def _rounds(room: Classroom, cfg: Schedule, pilot: Pilot, directory: Path) -> dict:
    """Collect, optimize and select by autonomous performance on training roads."""
    rng = np.random.default_rng(cfg.seed)
    optimizer = torch.optim.AdamW(room.student.parameters(), lr=cfg.learning_rate)
    replay = Replay()
    exercises = syllabus(room.course, cfg.advanced)
    rounds = []
    for i, probability in enumerate(cfg.teacher_probability, 1):
        dest = directory / "artifacts" / f"round-{i}"
        episodes = []
        for scene in pilot.train_scenes:
            for item in exercises:
                mask = (rng.random(item.case.ticks) < probability).tolist()
                episodes.append(room.episode(scene, item, dest, mask, replay))
        fit = replay.update(room.student, optimizer, cfg.updates, cfg.batch, rng)
        logger.info("Round %d fit %s", i, fit)
        check = directory / "checkpoints" / f"round-{i}.pt"
        selection_scenes = pilot.train_scenes[: cfg.selection_roads]
        torch.save(
            {
                "round": i,
                "weights": room.student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "actor_sha256": pilot.sha256,
                "teacher_sha256": cfg.sha256,
            },
            check,
        )
        result = room.evaluate(
            selection_scenes, exercises, directory / "artifacts" / f"select-{i}"
        )
        rank = ranking(result)
        logger.info("Round %d autonomous training rank %s", i, rank)
        rounds.append(
            {
                "round": i,
                "checkpoint": check.name,
                "fit": fit,
                "rollouts": episodes,
                "selection": result,
                "rank": rank,
            }
        )
        save(directory / "summary" / "metrics.json", {"rounds": rounds})
    best = max(rounds, key=lambda row: row["rank"])
    selected = directory / "checkpoints" / "student.pt"
    shutil.copyfile(directory / "checkpoints" / best["checkpoint"], selected)
    artifact = torch.load(selected, map_location="cpu", weights_only=True)
    room.student.load_state_dict(artifact["weights"])
    return {"rounds": rounds, "selected": best["round"], "sha256": sha256(selected)}


def _report(run_id: str, metrics: dict, smoke: bool) -> str:
    """Describe independently driven scores and keep mixed training runs separate."""
    lines = [
        f"# {run_id}",
        "",
        "Integration check only."
        if smoke
        else "Deterministic student, front RGB and speed, CARLA Town03.",
        "Frozen 003-A reasoning, trained residual action head. No teacher actions on evaluation.",
        f"Selected round {metrics['selected']} on training roads.",
        "",
        "| Task | Success | Collisions | Offroad | Peak m/s | Offset m |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in metrics["evaluation"].items():
        lines.append(
            f"| {name} | {result['successes']}/{result['episodes']} | {result['collisions']} | {result['departures']} | {result['peak_speed_mps']:.3f} | {result['mean_offset_m']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The student never reads map or actor state. Short lessons do not measure urban generalization.",
            "",
        ]
    )
    return "\n".join(lines)


def run(root: Path, config: Path, run_id: str, port: int, smoke: bool) -> None:
    """Start with the verified frozen model and allocate a unique online training ledger."""
    with config.open("rb") as f:
        cfg = Schedule(**tomllib.load(f))
    pilot = Pilot.load(Path(cfg.pilot))
    teacher = root / cfg.teacher
    if (
        sha256(teacher) != cfg.sha256
        or pilot.dt != DT
        or not pilot.course
        or not 1024 <= port <= 65533
    ):
        raise ValueError(
            "Expected a pinned 10 Hz teacher, a valid port and the configured curriculum"
        )
    if cfg.selection_roads > len(pilot.train_scenes):
        raise ValueError("Too few training roads")
    if smoke:
        cfg = replace(
            cfg,
            batch=4,
            updates=5,
            teacher_probability=[0.5],
            selection_roads=1,
            advanced=False,
        )
        lessons = [replace(item, horizon=5) for item in pilot.course.lessons[:2]]
        pilot = replace(
            pilot,
            train_scenes=pilot.train_scenes[:1],
            validation_scenes=pilot.validation_scenes[:1],
            course=replace(pilot.course, lessons=lessons, min_passes=1),
        )
    settings = {
        "schedule": asdict(cfg),
        "pilot": pilot.settings(),
        "port": port,
        "smoke": smoke,
    }
    torch.manual_seed(cfg.seed)
    with trial(
        root, config.resolve().parent.name, run_id, settings, cfg.seed
    ) as directory:
        start = ActorSource.read(root, pilot)
        sft = start.sft
        model, collate = start.build(root)
        model.eval().requires_grad_(False)
        camera = Camera(model, collate, sft.frames)
        student = ActionAdapter(model.action_type.numel()).to(model.action_type.device)
        if cfg.initial_student is not None:
            restore_student(
                student,
                root / cfg.initial_student,
                cfg.initial_sha256,
                pilot.sha256,
                cfg.sha256,
            )
        privileged = Controller(teacher, TESLA)
        with CarlaWorld(
            port, pilot.dt, (sft.width, sft.height), pilot.timeout
        ) as world:
            train = world.straight_roads(pilot.train_scenes)
            valid = world.straight_roads(pilot.validation_scenes)
            if (
                world.map_name.split("/")[-1] != pilot.map_name
                or set(train) & set(valid)
                or len(set(valid)) != len(valid)
            ):
                raise ValueError("Expected disjoint training and evaluation roads")
            env = {
                "map": world.map_name,
                "carla": world.version,
                "train": train,
                "held_out": valid,
                "source": start.source["provenance"]["settings"],
                "gpu": torch.cuda.get_device_name(),
                "gpu_selection": os.environ["CUDA_VISIBLE_DEVICES"],
                "cuda": torch.version.cuda,
                "trainable": sum(p.numel() for p in student.parameters()),
            }
            del start
            save(directory / "summary" / "environment.json", env)
            logger.info(
                "Camera %dx%d, history %d, adapter parameters %d on %s",
                sft.width,
                sft.height,
                sft.frames,
                env["trainable"],
                env["gpu"],
            )
            room = Classroom(world, camera, privileged, student, pilot.course)
            metrics = _rounds(room, cfg, pilot, directory)
            items = syllabus(pilot.course, cfg.advanced)
            evaluation = room.evaluate(
                pilot.validation_scenes, items, directory / "artifacts" / "evaluation"
            )
            metrics["evaluation"] = evaluation
            metrics["excluded"] = 0
            metrics["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
            save(directory / "summary" / "metrics.json", metrics)
            write_text(
                directory / "summary" / "report.md", _report(run_id, metrics, smoke)
            )
