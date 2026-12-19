"""Score straight driving and progressive stops from simulator outcomes only.

The runner owns scene selection, optimization and checkpoint persistence.
"""

import math
from dataclasses import dataclass
from statistics import mean

from rtra_vla.sim.interface import Transition


def stable_stop(steps: list[Transition]) -> bool:
    """Require an uninterrupted low-speed interval with a stationary leader 1 to 4 m away."""
    return bool(steps) and all(
        not step.done
        and step.clearance_m is not None
        and 1 <= step.clearance_m <= 4
        and abs(step.observation.speed_mps) <= 0.5
        for step in steps
    )


@dataclass(frozen=True)
class Lesson:
    """An unobstructed lane or a parked lead at a waypoint measured from spawn."""

    horizon: int
    min_distance_m: float
    lead_m: int | None = None

    def __post_init__(self) -> None:
        """Reject impossible horizons, nonpositive progress targets and invalid waypoints."""
        if type(self.horizon) is not int or not 5 <= self.horizon <= 30:
            raise ValueError("Expected 5 to 30 ticks per lesson")
        if not 0 < self.min_distance_m < 40:
            raise ValueError("Invalid minimum progress")
        if self.lead_m is not None and (
            type(self.lead_m) is not int
            or not 7 <= self.lead_m <= 40
            or self.min_distance_m >= self.lead_m
        ):
            raise ValueError("Invalid parked vehicle waypoint")


@dataclass(frozen=True)
class Course:
    """Keep speeds and lane tolerances fixed as stationary obstacles get closer."""

    launch_mps: float
    target_mps: float
    max_speed_mps: float
    max_mean_offset_m: float
    min_passes: int
    lessons: list[Lesson]

    def __post_init__(self) -> None:
        """Require an empty road first and strictly decreasing distances thereafter."""
        if not 0 < self.launch_mps <= self.target_mps < self.max_speed_mps < 12:
            raise ValueError("Invalid speed band")
        if not 0 < self.max_mean_offset_m < 1.5:
            raise ValueError("Invalid lane tolerance")
        if type(self.min_passes) is not int or self.min_passes < 1:
            raise ValueError("Invalid pass count")
        if not self.lessons or self.lessons[0].lead_m is not None:
            raise ValueError("Start on an empty lane")
        previous = math.inf
        for lesson in self.lessons[1:]:
            if lesson.lead_m is None or lesson.lead_m >= previous:
                raise ValueError("Parked cars must get closer")
            previous = lesson.lead_m

    def reward(self, step: Transition) -> float:
        """Reward smooth speed tracking and centering, tapering to rest two metres back.

        Safe ticks have nonnegative reward, so terminating cannot avoid future costs.
        """
        if step.done:
            return -12.0 if step.collision else -6.0
        speed = step.observation.speed_mps
        target = self.target_mps
        if step.clearance_m is not None:
            if step.clearance_m < 1:
                return 0.0
            target = min(target, math.sqrt(4 * max(0, step.clearance_m - 2)))
        steer, throttle, brake, reverse = step.executed
        error = (
            ((speed - target) / 2) ** 2
            + (step.offset_m / self.max_mean_offset_m) ** 2
            + steer**2
            + throttle * brake
            + reverse
        )
        return 1 / (1 + error)

    def success(self, lesson: Lesson, steps: list[Transition]) -> bool:
        """Require a completed safe drive, sustained motion or five stable stopping ticks."""
        if len(steps) != lesson.horizon or any(s.done for s in steps):
            return False
        if (
            sum(s.progress_m for s in steps) < lesson.min_distance_m
            or mean(s.offset_m for s in steps) > self.max_mean_offset_m
            or max(abs(s.observation.speed_mps) for s in steps) > self.max_speed_mps
        ):
            return False
        if lesson.lead_m is None:
            return steps[-1].observation.speed_mps >= self.target_mps / 2
        return all(
            s.clearance_m is not None and s.clearance_m >= 1 for s in steps
        ) and stable_stop(steps[-5:])

    def passed(self, successes: int, collisions: int, departures: int) -> bool:
        """Block advancement after any validation impact or departure."""
        return successes >= self.min_passes and collisions == departures == 0
