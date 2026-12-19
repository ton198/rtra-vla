"""Test map isolation and a proportional pass quota with an unchanged frozen camera."""

import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("carla")

from rtra_vla.imitation.config import Plan
from rtra_vla.imitation.transfer import Transfer

FOLDER = Path("experiments/101-frozen-driving")


@pytest.mark.parametrize("smoke", [False, True])
def test_course_transfer(smoke: bool) -> None:
    """Move a completed student to unseen roads without any training split or reward changes."""
    source = Plan.load(FOLDER / "steady.toml", "focused", smoke)
    with (FOLDER / "transfer.toml").open("rb") as stream:
        roads = Transfer(**tomllib.load(stream))
    target = roads.apply(source)
    assert source.camera() == target.camera()
    assert target.schedule == source.schedule
    assert source.pilot.map_name == "Town03" and source.pilot.train_scenes
    assert target.pilot.map_name == "Town01" and target.pilot.train_scenes == []
    assert target.pilot.validation_scenes == (
        [roads.smoke_scene] if smoke else roads.scenes
    )
    assert target.pilot.course == replace(
        source.pilot.course, min_passes=1 if smoke else 6
    )
    with pytest.raises(ValueError):
        roads.apply(target)


def test_invalid_roads() -> None:
    """Disallow duplicate test cases, held-out smoke IDs, odd scenes and empty splits."""
    for scenes in ([], [2, 2], [4], [3], [-2], [False]):
        with pytest.raises(ValueError):
            Transfer("Town01", scenes, 4)
    source = Plan.load(FOLDER / "train.toml", "original", False)
    assert Transfer("Town02", [0, 2, 6], 4).apply(source).pilot.course.min_passes == 3
