"""Exercise geometry, actuator exclusivity and deployment parity independently of CARLA."""

import math

import numpy as np
import pytest

from rtra_vla.planner.controls import Alignment, Target, approach_limit, pedals
from rtra_vla.planner.geometry import Route


def test_effort() -> None:
    """Any signed effort commands exactly one pedal or coasts without reverse."""
    for effort in np.linspace(-1, 1, 101):
        steer, gas, brake, reverse = pedals(0.2, effort)
        assert gas * brake == reverse == 0 and gas - brake == pytest.approx(effort)
        assert steer == 0.2
    for v in [np.nan, -1.1, 2]:
        with pytest.raises(ValueError):
            pedals(0, v)


def test_route() -> None:
    """Project onto the active stretch of a hairpin, even when the return is closer."""
    path = Route(np.array([[0, 0], [10, 0], [10, 0], [10, 2], [0, 2]]))
    assert path.length == 22
    pose = path.project(np.array([4.0, 1.2]), 0, 7)
    assert pose.along == 4 and pose.lateral == 1.2
    assert path.project(np.array([4.0, 1.2])).along == 18
    assert path.alignment(pose, 2 * math.pi, 3) == Alignment(-1.2, 0, 0)
    np.testing.assert_allclose(
        path.point(np.array([-2, 11, 23])), [[-2, 0], [10, 1], [-1, 2]]
    )
    with pytest.raises(ValueError):
        Route(np.zeros((2, 2)))


def test_stopping_margin() -> None:
    """Approach speed decreases with range and allows following a moving leader."""
    gaps = np.array([1.0, 3.0, 7.0, 10.0])
    cap = approach_limit(gaps, np.zeros_like(gaps))
    assert cap[0] < 0.1 and np.all(np.diff(cap) > 0)
    assert approach_limit(np.float32(2.45 + 0.75 * 5), np.float32(5)) == pytest.approx(
        5
    )


def test_learned_controller(tmp_path) -> None:
    """Fit synthetic transitions, differentiate through them and check a NumPy rollout."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("carla")
    from rtra_vla.planner.controls import TESLA, Controller
    from rtra_vla.planner.identify import fit
    from rtra_vla.planner.imagination import train

    rng = np.random.default_rng(5)
    data = rng.uniform(-1, 1, (500, 10)).astype("float32")
    data[:, 0] = np.arange(500) // 10
    data[:, 1] = 0
    data[:, 2] += 4
    data[:, 6] = data[:, 2] + data[:, 5] * 0.4
    data[:, 9] = data[:, 8] * 0.031 * data[:, 2]
    model, stats = fit(data)
    assert stats["speed_mae_mps"] < 0.01 and stats["yaw_mae_rad"] < 0.01
    torch.manual_seed(5)
    history = train(model, 5, 32, 8, 1, tmp_path)
    actor = Controller(tmp_path / "update-5.npz", TESLA)
    assert math.isfinite(history[-1]["speed_cost"])
    straight = actor.decide(4, Alignment(0, 0, 0), Target(5))
    assert straight[0] == 0
    left = actor.decide(4, Alignment(-1, -0.1, 0), Target(5))
    right = actor.decide(4, Alignment(1, 0.1, 0), Target(5))
    assert left[0] == pytest.approx(-right[0])
    actor.confirm(3, left)
    actor.reset()
    assert actor.decide(4, Alignment(0, 0, 0), Target(5)) == straight


def test_calibration(tmp_path) -> None:
    """Load each drivetrain independently and filter signed effort before splitting it."""
    from rtra_vla.planner.controls import LINCOLN, TESLA, Calibration, Controller

    weights = {
        f"{head}_{i}": np.zeros(shape)
        for head, dim in [("speed", 8), ("steer", 5)]
        for i, shape in enumerate([(1, dim), (1,), (1, 1), (1,), (1, 1), (1,)])
    }
    weights["speed_5"][0] = -0.7
    weights[TESLA] = [1, 1, 1, 0, 0, 0]
    weights[LINCOLN] = [0.5, 1, 1, 0, 0, 0]
    path = tmp_path / "policy.npz"
    np.savez(path, version=2, **weights)
    a = Controller(path, TESLA)
    b = Controller(path, LINCOLN)
    args = 4, Alignment(0, 0, 0), Target(5)
    assert a.decide(*args)[2] == pytest.approx(2 * b.decide(*args)[2])
    b.confirm(4, (0, 0.9, 0, 0))
    assert b.decide(*args)[1] > 0 and b.decide(*args)[2] == 0
    for k in [0, 1.5, float("nan")]:
        with pytest.raises(ValueError):
            Calibration(response=k)
