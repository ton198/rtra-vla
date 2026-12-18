"""Aggregate fresh state-action labels from camera rollouts and optimize the action head.

The simulator is advanced by the course runner. This trainer never reads an
offline expert dataset or a held-out example into its replay memory.
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from rtra_vla.data.storage import lines, read
from rtra_vla.planner.controls import Controller
from rtra_vla.planner.course import Case, drive, scenario, stress_cases, summary
from rtra_vla.rl.curriculum import Course, Lesson
from rtra_vla.sft.model import DrivingModel
from rtra_vla.sft.windows import Collator
from rtra_vla.sim.carla_world import CarlaWorld

from .student import ActionAdapter, Features, LearnerDriver, loss, supervision

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Exercise:
    """A basic lesson with unchanged gates or an additional challenge."""

    case: Case
    lesson: Lesson | None


def syllabus(course: Course, advanced: bool) -> list[Exercise]:
    """Preserve every basic task as harder scenes get added to the curriculum."""
    items = [Exercise(scenario(lesson), lesson) for lesson in course.lessons]
    if advanced:
        items.extend(Exercise(case, None) for case in stress_cases())
    return items


@dataclass(frozen=True)
class Camera:
    """A restored 003-A model and its input and history contracts."""

    model: DrivingModel
    collate: Collator
    frames: int


class Replay:
    """A CPU buffer containing the current run's training ticks only."""

    def __init__(self) -> None:
        """Allocate no example storage until a real episode has been completed."""
        self.inputs: list[Features] = []
        self.labels: list[Tensor] = []

    def add(self, observations: list[Features], rows: list[dict]) -> None:
        """Add a complete episode after checking one-to-one input and label alignment."""
        if len(observations) != len(rows) or not rows:
            raise ValueError("Mismatched or empty trajectory")
        labels = [supervision(row) for row in rows]
        self.inputs.extend(observations)
        self.labels.extend(labels)

    def update(
        self,
        model: ActionAdapter,
        optimizer: torch.optim.Optimizer,
        steps: int,
        batch: int,
        rng: np.random.Generator,
    ) -> dict:
        """Sample aggregated experience uniformly and train without backpropagating into 003."""
        model.train()
        device = next(model.parameters()).device
        values = []
        for _ in range(steps):
            indices = rng.integers(0, len(self.inputs), batch)
            inputs = Features.stack([self.inputs[i] for i in indices], device)
            labels = torch.stack([self.labels[i] for i in indices]).to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(inputs)
            objective = loss(pred, labels)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
            values.append(objective.detach())
        curve = torch.stack(values).cpu().numpy()
        model.eval()
        return {
            "samples": len(self.inputs),
            "updates": steps,
            "initial_loss": float(curve[0]),
            "last_loss": float(curve[-min(20, steps) :].mean()),
        }


@dataclass(frozen=True)
class Classroom:
    """Own the matched simulator, label policy and isolated camera-policy instances."""

    world: CarlaWorld
    camera: Camera
    teacher: Controller
    student: ActionAdapter
    course: Course

    def episode(
        self,
        scene: int,
        exercise: Exercise,
        directory: Path,
        demonstrate: list[bool],
        replay: Replay | None,
    ) -> dict:
        """Collect one fresh trajectory. Validation always runs without teacher takeover."""
        if replay is None and any(demonstrate):
            raise ValueError("No teacher takeover allowed on evaluation")
        driver = LearnerDriver(
            self.camera.model,
            self.camera.collate,
            self.camera.frames,
            self.student,
            demonstrate,
        )
        case = exercise.case
        row = drive(
            self.world,
            self.teacher,
            scene,
            case,
            self.course,
            directory,
            exercise.lesson,
            driver=driver,
        )
        key = f"{scene}-{case.name}"
        ticks = read(directory / f"{key}.jsonl")
        if replay is not None:
            replay.add(driver.inputs, ticks)
        elif row["teacher_ticks"]:
            raise RuntimeError("Unexpected intervention in a student-only trajectory")
        audit = []
        for tick, window, x, pred in zip(
            ticks, driver.history, driver.inputs, driver.predictions, strict=True
        ):
            if window.actions[-1].tolist() != torch.tensor(tick["executed"]).tolist():
                raise RuntimeError("Incorrect action history")
            audit.append(
                {
                    "frame": tick["frame"],
                    "tokens": window.decisions[-1].tolist(),
                    "proposal": x.state[6:].tolist(),
                    "student": pred,
                    "history": len(window.images),
                }
            )
        lines(directory / f"{key}-student.jsonl", audit)
        driver.history[0].images[-1].save(directory / f"{key}.jpg", quality=90)
        archive_episode(driver, directory, key, replay is not None)
        logger.info(
            "%s %s steps=%d teach=%d ok=%s peak=%.2f last=%.2f offset=%.3f gap=%s",
            directory.name,
            key,
            row["steps"],
            row["teacher_ticks"],
            row["success"],
            row["peak_speed_mps"],
            row["final_speed_mps"],
            row["mean_offset_m"],
            None if row["final_gap_m"] is None else round(row["final_gap_m"], 2),
        )
        return row

    def evaluate(
        self, scenes: list[int], items: list[Exercise], directory: Path
    ) -> dict:
        """Run every declared reset, counting early collisions and departures as failures."""
        scores = {}
        for item in items:
            rows = [
                self.episode(scene, item, directory, [False] * item.case.ticks, None)
                for scene in scenes
            ]
            scores[item.case.name] = summary(rows, self.course)
        return scores


def archive_episode(
    driver: LearnerDriver, directory: Path, key: str, training: bool
) -> None:
    """Keep teacher-labeled training features disjoint from closed-loop camera evidence."""
    if training:
        # Store CPU tensors without pickling application objects for later diagnostics.
        features = Features.stack(driver.inputs, torch.device("cpu"))
        torch.save(
            {
                "crops": features.crops,
                "hidden": features.hidden,
                "state": features.state,
            },
            directory / f"{key}-features.pt",
        )
    elif directory.name == "evaluation":
        images = directory / key
        images.mkdir()
        for index, window in enumerate(driver.history):
            window.images[-1].save(images / f"{index:04d}.jpg", quality=90)


def ranking(results: dict) -> tuple[int, int, float]:
    """Prefer collision-free closed loops, then solved resets, then reward per step."""
    rows = [row for group in results.values() for row in group["records"]]
    quality = sum(r["return"] / r["steps"] - 0.08 * r["effort_change"] for r in rows)
    if not math.isfinite(quality):
        raise ValueError("Invalid training utility")
    return (
        -sum(r["collision"] or r["offroad"] for r in rows),
        sum(r["success"] for r in rows),
        quality,
    )
