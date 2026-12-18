"""Check curriculum scoring, road scheduling and promotion without running the engine."""

from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from rtra_vla.rl.curriculum import Course, Lesson
from rtra_vla.sim.interface import Observation, Transition


@pytest.fixture
def course() -> Course:
    """Provide an empty lane followed by a far and then nearer obstacle."""
    return Course(
        3, 5, 6.5, 0.35, 3, [Lesson(16, 4), Lesson(30, 7, 16), Lesson(30, 4, 13)]
    )


@pytest.fixture
def driving() -> Transition:
    """Represent one clean tenth of a second at the target speed."""
    obs = Observation(Image.new("RGB", (2, 2)), 5, 1)
    return Transition(obs, (0, 0.5, 0, 0), 0.5, 0, False, False, None)


def test_straight(course: Course, driving: Transition) -> None:
    """Reject overspeed, drift, incomplete trials and stopping on an unobstructed road."""
    straight = course.lessons[0]
    assert course.success(straight, [driving] * 16)
    assert not course.success(straight, [driving] * 15)
    for bad in (
        replace(driving, observation=replace(driving.observation, speed_mps=7)),
        replace(driving, offset_m=0.36),
        replace(driving, observation=replace(driving.observation, speed_mps=0)),
        replace(driving, collision=True),
        replace(driving, offroad=True),
    ):
        assert course.reward(bad) < course.reward(driving)
        assert not course.success(straight, [bad] * 16)
    assert not course.success(straight, [replace(driving, progress_m=0.1)] * 16)


def test_stop(course: Course, driving: Transition) -> None:
    """Reward a stable stop only after closing enough distance, never contact."""
    far = course.lessons[1]
    approach = replace(driving, clearance_m=8, progress_m=0.35)
    close = replace(driving, clearance_m=2)
    stop = replace(
        close, progress_m=0, observation=replace(driving.observation, speed_mps=0)
    )
    assert course.reward(stop) > course.reward(close) >= 0
    assert course.reward(approach) > course.reward(replace(stop, clearance_m=8))
    assert course.reward(replace(stop, collision=True)) < 0
    assert course.success(far, [approach] * 25 + [stop] * 5)
    assert not course.success(far, [stop] * 30)
    for bad in (close, replace(stop, clearance_m=0.9), replace(stop, clearance_m=5)):
        assert not course.success(far, [approach] * 25 + [bad] + [stop] * 4)


def test_promotion(course: Course) -> None:
    """Require both the minimum success count and clean safety outcomes on all routes."""
    assert course.passed(3, 0, 0)
    assert not course.passed(2, 0, 0)
    assert not course.passed(3, 1, 0)
    assert not course.passed(3, 0, 1)
    with pytest.raises(ValueError, match="closer"):
        replace(course, lessons=[course.lessons[0], *reversed(course.lessons[1:])])


def test_schedule(tmp_path: Path) -> None:
    """Keep legacy pilot configuration compatible and smoke tests limited to stage one."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("carla")
    from rtra_vla.rl.carla_experiment import Pilot

    source = Path("experiments/005-curriculum/train.toml")
    pilot = Pilot.load(source)
    prior = Pilot.load(Path("experiments/004-closed-loop/train.toml"))
    assert "course" not in prior.settings() and prior.smoke().horizon == 4
    assert pilot.sha256 == prior.sha256 and len(pilot.course.lessons) == 3
    assert len(pilot.smoke().course.lessons) == 1
    for replacement in ("min_passes = 5", "min_passes = 0"):
        path = tmp_path / "invalid.toml"
        path.write_text(source.read_text().replace("min_passes = 3", replacement))
        with pytest.raises(ValueError, match="[Pp]ass count"):
            Pilot.load(path)


def test_exploration() -> None:
    """Vary longitudinal exploration only and preserve the inherited offline settings."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("carla")
    from rtra_vla.rl.carla_experiment import Pilot
    from rtra_vla.rl.config import Settings

    origin = Settings.load(Path("experiments/003-continuous-rl/train.toml"), 0)
    pilot = Pilot.load(Path("experiments/005-curriculum/train.toml"))
    baseline = replace(pilot, sigma=None)
    assert "sigma" not in baseline.settings()
    assert baseline.policy_settings(origin).sigma == origin.sigma
    effective = pilot.policy_settings(origin)
    assert effective.sigma == [origin.sigma[0], 2.5, 2.0]
    assert replace(effective, sigma=origin.sigma) == baseline.policy_settings(origin)
    with pytest.raises(ValueError, match="standard deviations"):
        replace(pilot, sigma=[0.1, 0.0, 1.0]).policy_settings(origin)
