"""Resolve the frozen camera, simulation and imitation budgets from tracked settings.

The original SFT data releases, adapter ranks, RL actor and optimizer are unused.
"""

import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from rtra_vla.data.tokenization import BUDGET, MODEL, REVISION
from rtra_vla.planner.controls import DT
from rtra_vla.rl.carla_experiment import Pilot
from rtra_vla.sft.config import Config

from .training import Budget, validate_logits


@dataclass(frozen=True)
class Schedule:
    """Keep teacher, split and training budgets identical across the paired prompts."""

    architecture: str
    pilot: str
    skill: str
    teacher: str
    teacher_sha256: str
    seed: int
    selection_roads: int
    advanced: bool
    teacher_probability: list[float]
    warmup: Budget
    joint: Budget
    aggregate: Budget
    initial_logits: list[float] | None = None
    actuation: str = "raw"

    def __post_init__(self) -> None:
        """Enforce the frozen encoder warmup and a final autonomous aggregation round."""
        if (
            type(self.seed) is not int
            or self.seed < 0
            or type(self.advanced) is not bool
        ):
            raise ValueError("Invalid seed or stage")
        if type(self.selection_roads) is not int or self.selection_roads < 1:
            raise ValueError("Need at least one training road for checkpoint selection")
        if (
            self.warmup.encoder_lr
            or min(self.joint.encoder_lr, self.aggregate.encoder_lr) <= 0
        ):
            raise ValueError("Only decoder warmup must freeze the action encoder")
        if self.initial_logits is not None:
            validate_logits(self.initial_logits)
        if self.actuation not in ("raw", "net"):
            raise ValueError("Actuation must be raw or net")
        p = self.teacher_probability
        if (
            not p
            or not all(0 <= x <= 1 for x in p)
            or p != sorted(p, reverse=True)
            or p[-1] != 0
        ):
            raise ValueError("Interventions must decrease to zero")


@dataclass(frozen=True)
class Plan:
    """One resolved and validated course. Prompt choice never changes the demonstrations."""

    schedule: Schedule
    sft: Config
    pilot: Pilot
    smoke: bool

    @classmethod
    def load(cls, path: Path, variant: str, smoke: bool) -> "Plan":
        """Take the camera/MLP sizes and course only, dropping all parent weights."""
        with path.open("rb") as stream:
            fields = tomllib.load(stream)
        # A single tracked base keeps the paired course and all optimizer budgets identical.
        base = fields.pop("base", None)
        if base is not None:
            with (path.parent / base).open("rb") as stream:
                defaults = tomllib.load(stream)
            for key in ("warmup", "joint", "aggregate"):
                fields[key] = defaults[key] | fields.get(key, {})
            fields = defaults | fields
        for key in ("warmup", "joint", "aggregate"):
            fields[key] = Budget(**fields[key])
        cfg = Schedule(**fields)
        sft = Config.load(Path(cfg.architecture))
        pilot = Pilot.load(Path(cfg.pilot))
        if (
            pilot.dt != DT
            or not pilot.course
            or cfg.selection_roads > len(pilot.train_scenes)
        ):
            raise ValueError("Require a 10 Hz course with enough training roads")
        skill = (path.parent / cfg.skill).read_text().strip()
        if not skill or variant not in ("original", "skill", "demonstrate"):
            raise ValueError("Select a nonempty prompt or record the teacher")
        sft = replace(
            sft, rank=0, alpha=0, prompt=skill if variant == "skill" else sft.prompt
        )
        if smoke:
            cfg = replace(
                cfg,
                selection_roads=1,
                advanced=False,
                teacher_probability=[0.5, 0.0],
                warmup=replace(cfg.warmup, batch=8, updates=6),
                joint=replace(cfg.joint, updates=2),
                aggregate=replace(cfg.aggregate, updates=2),
            )
            lessons = [replace(item, horizon=8) for item in pilot.course.lessons[:2]]
            pilot = replace(
                pilot,
                train_scenes=pilot.train_scenes[:1],
                validation_scenes=pilot.validation_scenes[:1],
                course=replace(pilot.course, lessons=lessons, min_passes=1),
            )
        return cls(cfg, sft, pilot, smoke)

    def simulation(self) -> dict:
        """Return all inputs that must match before reusing an RGB demonstration set."""
        return {
            "teacher": self.schedule.teacher,
            "teacher_sha256": self.schedule.teacher_sha256,
            "map": self.pilot.map_name,
            "dt": self.pilot.dt,
            "timeout": self.pilot.timeout,
            "train": self.pilot.train_scenes,
            "held_out": self.pilot.validation_scenes,
            "course": asdict(self.pilot.course),
            "advanced": self.schedule.advanced,
            "width": self.sft.width,
            "height": self.sft.height,
            "smoke": self.smoke,
        }

    def camera(self) -> dict:
        """Identify the exact language, image and action contracts for a student."""
        return {
            "model": MODEL,
            "revision": REVISION,
            "budget": BUDGET,
            "frames": self.sft.frames,
            "head_width": self.sft.head_width,
            "embedding_width": self.sft.embedding_width,
            "rank": self.sft.rank,
            "prompt": self.sft.prompt,
            "clip_norm": self.sft.clip_norm,
        }
