"""Load shared CARLA timing, road splits and course thresholds without a policy checkpoint."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from .curriculum import Course, Lesson


@dataclass(frozen=True)
class Pilot:
    """Simulator settings for collecting demonstrations and testing independent policies."""

    map_name: str
    dt: float
    timeout: float
    train_scenes: list[int]
    validation_scenes: list[int]
    course: Course

    @classmethod
    def load(cls, path: Path) -> "Pilot":
        """Check disjoint straight roads and attainable scoring thresholds before launch."""
        with path.open("rb") as stream:
            fields = tomllib.load(stream)
        course = fields.pop("course", None)
        if not isinstance(course, dict) or not isinstance(course.get("lessons"), list):
            raise TypeError(f"Require a course with lessons in {path}")
        lessons = [Lesson(**item) for item in course.pop("lessons")]
        cfg = cls(course=Course(lessons=lessons, **course), **fields)
        if not cfg.map_name or not (0 < cfg.dt <= 0.1 and 0 < cfg.timeout < 300):
            raise ValueError("Invalid CARLA map or timing")
        for scenes in (cfg.train_scenes, cfg.validation_scenes):
            if not scenes or any(type(i) is not int or i < 0 or i % 2 for i in scenes):
                raise ValueError("Use nonnegative even scene IDs for the course")
            if len(set(scenes)) != len(scenes):
                raise ValueError("Repeated course scene")
        if set(cfg.train_scenes) & set(cfg.validation_scenes):
            raise ValueError("Validation routes must be held out")
        if cfg.course.min_passes > len(cfg.validation_scenes):
            raise ValueError("Pass count exceeds validation set")
        return cfg
