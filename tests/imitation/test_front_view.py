"""Check paired CARLA image swaps using the public camera on small CPU images.

Training data collection, expert behavior and closed-loop scoring live elsewhere.
"""

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("carla")

from rtra_vla.data.storage import read
from rtra_vla.imitation.front_view import compare_views
from rtra_vla.imitation.policy import Camera, Driver
from rtra_vla.imitation.training import Sample
from tests.imitation.test_policy import camera_fixture, observation


def _drive(camera: Camera, clip: str, base: int, brake: float) -> list[Sample]:
    """Build different two-tick clips sharing only the initial speed."""
    driver = Driver(camera, [True, True])
    action = (0.0, 0.0, brake, 0.0)
    for i in range(2):
        obs = replace(observation(base + i), speed_mps=2.0 - i * brake)
        driver.propose(obs)
        driver.confirm(action)
    return [Sample(clip, d, action) for d in driver.history]


def test_image_intervention(tmp_path: Path) -> None:
    """Replace only the new image, retaining the earlier receipts, RGB and original speed."""
    camera = camera_fixture()
    far = _drive(camera, "6-far", 5, 0)
    near = _drive(camera, "6-near", 180, 0.1)
    f = far[0].decision
    n = near[0].decision
    before = f.window.actions.clone()
    expected = camera.decide(
        [[f]], [replace(observation(181), frame=6, speed_mps=2.0)]
    )[0]
    path = tmp_path / "pairs.jsonl"
    metrics = compare_views(camera, far + near, [6], "far", "near", path)
    assert metrics["all"] == metrics["brake_contrast"]
    assert metrics["all"]["pairs"] == 2
    assert metrics["all"]["teacher_difference"] == pytest.approx(0.1)
    a, b = read(path)
    assert a["far_history_near_image"]["student"] == list(n.proposal)
    assert a["near_history_far_image"]["student"] == list(f.proposal)
    assert a["image_difference"] == pytest.approx(a["student_difference"])
    assert (
        b["far_history_near_image"]["tokens"] == expected.window.decisions[-1].tolist()
    )
    assert b["far_history_near_image"]["student"] == list(expected.proposal)
    assert torch.equal(f.window.actions, before)


def test_pair_coverage(tmp_path: Path) -> None:
    """Fail on missing or ragged trajectories and keep an empty contrast score missing."""
    camera = camera_fixture()
    samples = _drive(camera, "0-far", 2, 0) + _drive(camera, "0-near", 60, 0)
    path = tmp_path / "empty.jsonl"
    for clips, scenes in [
        (samples[:-1], [0]),
        (samples, [0, 0]),
        (samples, [0, 6]),
        (samples, []),
    ]:
        with pytest.raises(ValueError, match="pair per road"):
            compare_views(camera, clips, scenes, "far", "near", path)
    contrast = compare_views(camera, samples, [0], "far", "near", path)[
        "brake_contrast"
    ]
    assert contrast["pairs"] == 0 and contrast["image_difference"] is None
