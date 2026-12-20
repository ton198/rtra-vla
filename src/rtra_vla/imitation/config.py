"""Resolve the frozen-camera training recipe against shared VLA and CARLA settings."""

import math
import re
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from rtra_vla.data.tokenization import BUDGET, MODEL, REVISION
from rtra_vla.expert.controls import DT
from rtra_vla.sim.archives import previous_reference
from rtra_vla.sim.config import Pilot
from rtra_vla.vla.config import ModelConfig
from rtra_vla.vla.windows import validate_question

from .training import Budget, pairs_per_batch, validate_logits, validate_pair_weight

VARIANTS = ("demonstrate", "original", "skill", "focused")


@dataclass(frozen=True)
class Focus:
    """Use a single system prompt, optionally followed by a fixed question per image."""

    skill: str
    question: str | None = None

    def __post_init__(self) -> None:
        """Reject invalid filenames or reserved question tokens before model loading."""
        if not self.skill.strip():
            raise ValueError("Need a focus skill path")
        if self.question is not None:
            validate_question(self.question)


@dataclass(frozen=True)
class WarmStart:
    """Pin the selected student or a named stage of a completed run."""

    run_id: str
    sha256: str
    stage: str | None = None

    def __post_init__(self) -> None:
        """Require a single run ID and an exact checksum before loading weights."""
        if self.stage is not None and not re.fullmatch(
            r"initial|decoder|joint|online-[1-9][0-9]*", self.stage
        ):
            raise ValueError("Invalid warm start stage")
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.run_id
        ) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("Need a run ID and a pinned checkpoint SHA-256")


def decision_prompt(text: str, width: int) -> str:
    """Change only the explicit token count for a variable-width driving instruction."""
    if type(width) is not int or width < 1:
        raise ValueError("Expected a positive decision width")
    if width == BUDGET:
        return text
    rule = f"Use exactly {BUDGET} English tokens."
    if "Use exactly" not in text:
        return text
    if text.count(rule) != 1:
        raise ValueError("Expected a unique length instruction")
    return text.replace(rule, f"Use exactly {width} English tokens.")


@dataclass(frozen=True)
class Schedule:
    """Keep teacher, split and training budgets identical across the paired prompts."""

    architecture: str
    original_prompt: str
    clip_norm: float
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
    focus: Focus | None = None
    pair_weight: float | None = None
    deterministic_updates: bool = False
    decision_tokens: int = BUDGET
    warm_start: WarmStart | None = None
    decoding: str = "greedy"
    plain_speed: bool = False
    history_dropout: float = 0.0
    brake_weight: float = 1.0

    def __post_init__(self) -> None:
        """Enforce the frozen encoder warmup and a final autonomous aggregation round."""
        if (
            type(self.seed) is not int
            or self.seed < 0
            or type(self.advanced) is not bool
            or type(self.deterministic_updates) is not bool
        ):
            raise ValueError("Invalid seed or stage")
        if (
            not isinstance(self.original_prompt, str)
            or not self.original_prompt.strip()
        ):
            raise ValueError("Require a nonempty original prompt")
        if (
            type(self.clip_norm) not in (int, float)
            or not math.isfinite(self.clip_norm)
            or self.clip_norm <= 0
        ):
            raise ValueError("Invalid gradient norm limit")
        if type(self.selection_roads) is not int or self.selection_roads < 1:
            raise ValueError("Need at least one training road for checkpoint selection")
        if (
            self.warmup.encoder_lr
            or min(self.joint.encoder_lr, self.aggregate.encoder_lr) <= 0
        ):
            raise ValueError("Only decoder warmup must freeze the action encoder")
        if self.initial_logits is not None:
            validate_logits(self.initial_logits)
        if type(self.plain_speed) is not bool:
            raise ValueError("Expected boolean plain_speed")
        if (
            type(self.history_dropout) not in (int, float)
            or not 0 <= self.history_dropout < 1
        ):
            raise ValueError("History dropout must be in [0, 1)")
        if (
            type(self.brake_weight) not in (int, float)
            or not math.isfinite(self.brake_weight)
            or self.brake_weight < 1
        ):
            raise ValueError("Brake weight must be finite and at least one")
        if self.decoding not in ("greedy", "qwen"):
            raise ValueError("Decoding must be greedy or qwen")
        if self.actuation not in ("raw", "net"):
            raise ValueError("Actuation must be raw or net")
        if self.pair_weight is not None:
            validate_pair_weight(self.pair_weight)
            for budget in (self.warmup, self.joint, self.aggregate):
                pairs_per_batch(budget.batch)
        p = self.teacher_probability
        if (
            not p
            or not all(0 <= x <= 1 for x in p)
            or p != sorted(p, reverse=True)
            or p[-1] != 0
        ):
            raise ValueError("Interventions must decrease to zero")


def _schedule_fields(path: Path, parents: tuple[Path, ...] = ()) -> dict:
    """Resolve tracked schedule overrides, merging only the three optimizer tables."""
    path = path.resolve()
    if path in parents:
        raise ValueError(f"Circular schedule inheritance at {path}")
    with path.open("rb") as stream:
        fields = tomllib.load(stream)
    base = fields.pop("base", None)
    if base is None:
        return fields
    defaults = _schedule_fields(path.parent / base, (*parents, path))
    for key in ("warmup", "joint", "aggregate"):
        fields[key] = defaults[key] | fields.get(key, {})
    return defaults | fields


@dataclass(frozen=True)
class Plan:
    """One resolved and validated course. Prompt choice never changes the demonstrations."""

    schedule: Schedule
    model: ModelConfig
    prompt: str
    pilot: Pilot
    smoke: bool
    frame_question: str | None

    @classmethod
    def load(cls, path: Path, variant: str, smoke: bool) -> "Plan":
        """Resolve the course and prompt without loading any model parameters."""
        fields = _schedule_fields(path)
        for key in ("warmup", "joint", "aggregate"):
            fields[key] = Budget(**fields[key])
        if "focus" in fields:
            fields["focus"] = Focus(**fields["focus"])
        if "warm_start" in fields:
            fields["warm_start"] = WarmStart(**fields["warm_start"])
            # Never apply an inherited constant-logit initialization after loading weights.
            fields["initial_logits"] = None
        cfg = Schedule(**fields)
        model = ModelConfig.load(Path(cfg.architecture))
        pilot = Pilot.load(Path(cfg.pilot))
        if pilot.dt != DT or cfg.selection_roads > len(pilot.train_scenes):
            raise ValueError("Require a 10 Hz course with enough training roads")
        if variant not in VARIANTS or (variant == "focused" and cfg.focus is None):
            raise ValueError(f"Unsupported prompt variant {variant} for {path}")
        prompt = cfg.original_prompt
        question = None
        if variant in ("skill", "focused"):
            variant_file = cfg.skill
            if variant == "focused":
                question = cfg.focus.question
                variant_file = cfg.focus.skill
            prompt = (path.parent / variant_file).read_text().strip()
        if not prompt:
            raise ValueError("Expected a nonempty driving prompt")
        if variant != "demonstrate":
            prompt = decision_prompt(prompt, cfg.decision_tokens)
        if smoke:
            cfg = replace(
                cfg,
                selection_roads=1,
                advanced=False,
                teacher_probability=[0.5 if any(cfg.teacher_probability) else 0.0, 0.0],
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
        return cls(cfg, model, prompt, pilot, smoke, question)

    @property
    def pre_joint_stage(self) -> str:
        """Locate the initial encoder for diagnostics with or without decoder warmup."""
        return "initial" if self.schedule.warm_start is not None else "decoder"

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
            "width": self.model.width,
            "height": self.model.height,
            "smoke": self.smoke,
        }

    def matches_simulation(self, recorded: dict) -> bool:
        """Allow only the old teacher directory name, retaining the hash and all settings."""
        expected = self.simulation()
        if recorded == expected:
            return True
        expected["teacher"] = previous_reference(self.schedule.teacher)
        return recorded == expected

    def camera(self) -> dict:
        """Identify the exact language, image and action contracts for a student."""
        return {
            "model": MODEL,
            "revision": REVISION,
            "budget": self.schedule.decision_tokens,
            "frames": self.model.frames,
            "head_width": self.model.head_width,
            "embedding_width": self.model.embedding_width,
            # Historical camera manifests record zero for a native backbone.
            "rank": 0,
            "prompt": self.prompt,
            "clip_norm": self.schedule.clip_norm,
            **({"speed_format": "plain"} if self.schedule.plain_speed else {}),
            **(
                {"frame_question": self.frame_question}
                if self.frame_question is not None
                else {}
            ),
        }
