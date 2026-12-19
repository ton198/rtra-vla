"""Verify transition from recorded RGB to autonomous live images without clearing history."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("peft")

from rtra_vla.data.schema import Action
from rtra_vla.data.storage import lines, read
from rtra_vla.imitation.holding import extend_stop
from rtra_vla.sim.interface import Observation, Transition
from tests.imitation.test_policy import camera_fixture


class Parked:
    """A stationary two-metre gap, with an optional restart or impact in the suffix."""

    def __init__(self, moving: bool, impact: bool) -> None:
        """Set deterministic behavior after the first step."""
        self.moving = moving
        self.impact = impact

    def reset(self, seed: int) -> Observation:
        """Supply a fresh scene whose live pixels differ from the archived prefix."""
        assert seed == 1
        self.frame = 100
        return Observation(Image.new("RGB", (4, 4)), 0.0, self.frame)

    def step(self, command: Action) -> Transition:
        """Echo control while returning distinct live RGB at each step."""
        self.frame += 1
        speed = 1.0 if self.moving and self.frame == 102 else 0.0
        obs = Observation(
            Image.new("RGB", (4, 4), (self.frame, 0, 0)), speed, self.frame
        )
        return Transition(
            obs, command, 0.0, 0.0, self.frame == 102 and self.impact, False, 2.0
        )


@pytest.mark.parametrize(
    "moving,impact", [(False, False), (True, False), (False, True)]
)
def test_stop_continuation(tmp_path: Path, moving: bool, impact: bool) -> None:
    """Verify the prefix, keep past actions during live driving and stop on any contact."""
    camera = camera_fixture()
    camera.collate.processor.tokenizer.decode = str
    prefix = tmp_path / "course"
    output = tmp_path / "hold"
    image = Image.new("RGB", (4, 4), (240, 8, 4))
    d = camera.decide([[]], [Observation(image, 0.0, 10)])[0]
    np.save(
        prefix.with_suffix(".npy"), np.stack([np.asarray(image)]), allow_pickle=False
    )
    tick = {
        "frame": 10,
        "next_frame": 11,
        "speed_mps": 0.0,
        "next_speed_mps": 0.0,
        "teacher_controlled": False,
        "command": d.request,
        "executed": d.request,
        "progress_m": 0.0,
        "offset_m": 0.0,
        "clearance_m": 2.0,
    }
    lines(prefix.with_suffix(".jsonl"), [tick])
    recorded = tmp_path / "course-student.jsonl"
    lines(
        recorded,
        [
            {
                "frame": 10,
                "tokens": d.window.decisions[-1].tolist(),
                "student": d.proposal,
            }
        ],
    )
    sim = Parked(moving, impact)
    result = extend_stop(sim, camera, 0, prefix, output, 1, 3)
    assert result["held"] is (not moving and not impact)
    assert result["steps"] == (1 if impact else 3)
    assert np.load(output.with_suffix(".npy"))[0, 0, 0, 0] == 101
    row = read(output.with_suffix(".jsonl"))[0]
    assert row["frame"] == 101 and row["history"] == 2
    lines(prefix.with_suffix(".jsonl"), [{**tick, "clearance_m": 2.5}])
    with pytest.raises(ValueError, match="physics mismatch"):
        extend_stop(sim, camera, 0, prefix, output, 1, 3)
    lines(prefix.with_suffix(".jsonl"), [{**tick, "teacher_controlled": True}])
    with pytest.raises(ValueError, match="decision mismatch"):
        extend_stop(sim, camera, 0, prefix, output, 1, 3)
