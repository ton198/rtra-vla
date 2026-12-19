"""Evaluate a state teacher or camera student on the signed-off short courses and stress probes.

The same trajectory recorder is used for candidate selection and held-out roads.
All decisions happen before advancing the corresponding simulation frame.
"""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Protocol

import numpy as np

from rtra_vla.data.schema import Action
from rtra_vla.data.storage import lines
from rtra_vla.rl.curriculum import Course, Lesson
from rtra_vla.sim.carla_world import CarlaWorld
from rtra_vla.sim.interface import Observation, Transition

from .controls import Alignment, Controller, Target
from .geometry import Route


class CameraDriver(Protocol):
    """A single episode driver with no access to routes, actors, labels or event flags."""

    def propose(self, obs: Observation) -> Action | None:
        """Choose from RGB and speed, or explicitly defer one training tick to the teacher."""
        ...

    def confirm(self, executed: Action) -> None:
        """Write the command applied by the simulator to the next observation's history."""
        ...


@dataclass(frozen=True)
class Case:
    """One CARLA reset with an optional parked, moving or braking leader."""

    name: str
    ticks: int
    lead_m: int | None = None
    moving: bool = False
    brake_at: int | None = None
    offset: float = 0
    yaw: float = 0


def observe(
    world: CarlaWorld, path: Route, speed: float, cruise: float
) -> tuple[Alignment, Target]:
    """Compute privileged teacher inputs from the current CARLA frame only."""
    pose = world.ego.get_transform()
    xy = np.array([pose.location.x, pose.location.y])
    route = path.alignment(path.project(xy), math.radians(pose.rotation.yaw), speed)
    gap = world.clearance()
    if gap is None:
        return route, Target(cruise)
    lead = world.lead.get_velocity().dot(
        world.lead.get_transform().get_forward_vector()
    )
    return route, Target(cruise, gap, lead)


def scenario(lesson: Lesson) -> Case:
    """Translate the existing straight or parked-vehicle lesson without changing its gate."""
    name = f"stop-{lesson.lead_m}" if lesson.lead_m else "straight"
    return Case(name, lesson.horizon, lesson.lead_m)


def stress_cases() -> list[Case]:
    """Probe lane recovery and changing lead motion over longer intervals."""
    return [
        Case("recover-left", 55, offset=-0.55, yaw=-4),
        Case("recover-right", 55, offset=0.55, yaw=4),
        Case("follow", 55, lead_m=13, moving=True),
        Case("sudden-stop", 65, lead_m=13, moving=True, brake_at=27),
    ]


def _stress_success(case: Case, steps: list[Transition], course: Course) -> bool:
    """Require recovery on a long straight or genuine progress behind the leader."""
    if len(steps) != case.ticks or any(s.done for s in steps):
        return False
    if max(abs(s.observation.speed_mps) for s in steps) > course.max_speed_mps:
        return False
    if max(s.offset_m for s in steps[-10:]) > 0.25:
        return False
    distance = sum(s.progress_m for s in steps)
    last = steps[-1]
    if not case.moving:
        return (
            distance >= 19 and abs(last.observation.speed_mps - course.target_mps) < 1
        )
    if min(s.clearance_m for s in steps) < 1 or distance < 8:
        return False
    if case.brake_at:
        return all(
            s.clearance_m <= 4 and abs(s.observation.speed_mps) <= 0.5
            for s in steps[-5:]
        )
    return last.clearance_m <= 12 and last.observation.speed_mps > 2


def drive(
    world: CarlaWorld,
    controller: Controller,
    scene: int,
    case: Case,
    course: Course,
    save_at: Path,
    lesson: Lesson | None = None,
    *,
    driver: CameraDriver | None = None,
) -> dict:
    """Execute an entire fresh trial, retaining state, commands, receipts and diagnostics."""
    controller.reset()
    world.launch_mps = course.launch_mps
    if case.lead_m:
        world.lead_m = case.lead_m
    obs = world.reset(
        scene + int(case.lead_m is not None), lateral_m=case.offset, yaw_deg=case.yaw
    )
    path = Route(world.path)
    steps = []
    rows = []
    for t in range(case.ticks):
        route, target = observe(world, path, obs.speed_mps, course.target_mps)
        proposal = driver.propose(obs) if driver is not None else None
        reference = controller.decide(obs.speed_mps, route, target)
        cmd = reference if proposal is None else proposal
        if case.moving:
            brake = case.brake_at is not None and t >= case.brake_at
            # A separate vehicle uses simple speed feedback to present a moving obstacle.
            world.drive_lead(
                0.0
                if brake
                else min(0.7, max(0, 0.3 + 0.38 * (3.8 - target.lead_speed))),
                1.0 if brake else 0.0,
            )
        step = world.step(cmd)
        controller.confirm(obs.speed_mps, step.executed)
        if driver is not None:
            driver.confirm(step.executed)
        steps.append(step)
        rows.append(
            {
                "frame": obs.frame,
                "speed_mps": obs.speed_mps,
                "target": asdict(target),
                "alignment": asdict(route),
                "command": cmd,
                "teacher": reference,
                "teacher_controlled": proposal is None,
                "executed": step.executed,
                "next_frame": step.observation.frame,
                "next_speed_mps": step.observation.speed_mps,
                "offset_m": step.offset_m,
                "clearance_m": step.clearance_m,
                "progress_m": step.progress_m,
                "collision": step.collision,
                "offroad": step.offroad,
            }
        )
        obs = step.observation
        if step.done:
            break
    save_at.mkdir(parents=True, exist_ok=True)
    lines(save_at / f"{scene}-{case.name}.jsonl", rows)
    success = (
        course.success(lesson, steps)
        if lesson
        else _stress_success(case, steps, course)
    )
    gaps = [s.clearance_m for s in steps if s.clearance_m is not None]
    efforts = np.array([s.executed[1] - s.executed[2] for s in steps])
    return {
        "case": case.name,
        "scene": scene,
        "success": success,
        "steps": len(steps),
        "teacher_ticks": sum(r["teacher_controlled"] for r in rows),
        "collision": steps[-1].collision,
        "offroad": steps[-1].offroad,
        "return": sum(course.reward(s) for s in steps),
        "distance_m": sum(s.progress_m for s in steps),
        "mean_offset_m": mean(s.offset_m for s in steps),
        "peak_speed_mps": max(abs(s.observation.speed_mps) for s in steps),
        "final_speed_mps": obs.speed_mps,
        "min_gap_m": min(gaps) if gaps else None,
        "final_gap_m": steps[-1].clearance_m,
        "peak_lead_speed_mps": max(r["target"]["lead_speed"] for r in rows),
        "effort_change": float(np.abs(np.diff(efforts, prepend=0)).mean()),
        "conflicts": sum(s.executed[1] * s.executed[2] > 0 for s in steps),
    }


def summary(records: list[dict], course: Course) -> dict:
    """Count all resets in the denominator, including collisions and premature ends."""
    success = sum(r["success"] for r in records)
    collisions = sum(r["collision"] for r in records)
    departures = sum(r["offroad"] for r in records)
    return {
        "successes": success,
        "episodes": len(records),
        "passed": course.passed(success, collisions, departures),
        "collisions": collisions,
        "departures": departures,
        "conflicts": sum(r["conflicts"] for r in records),
        **{
            k: mean(r[k] for r in records)
            for k in ("return", "mean_offset_m", "peak_speed_mps", "effort_change")
        },
        "records": records,
    }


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
