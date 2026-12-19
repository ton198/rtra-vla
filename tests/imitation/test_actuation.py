"""Check the execution boundary, source checks and isolation of the frozen camera."""

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("carla")

from rtra_vla.data.storage import save
from rtra_vla.imitation.config import Plan
from rtra_vla.imitation.evaluation import evaluation_plan
from rtra_vla.imitation.policy import Driver
from rtra_vla.planner.controls import exclusive_pedals
from tests.imitation.test_policy import camera_fixture, observation


def test_physical_pedals() -> None:
    """Preserve steering, signed pedal difference and reverse, including exact ties."""
    assert exclusive_pedals((-0.1, 0.5, 0.2, 1)) == pytest.approx((-0.1, 0.3, 0, 1))
    assert exclusive_pedals((0.1, 0.2, 0.6, 0)) == pytest.approx((0.1, 0, 0.4, 0))
    assert exclusive_pedals((1, 0.5, 0.5, 1)) == (1, 0, 0, 1)
    with pytest.raises(ValueError):
        exclusive_pedals((0, 1.1, 1, 0))


def test_same_model_different_receipts() -> None:
    """Actuation can only affect a later decision through what the simulator confirms."""
    camera = camera_fixture()
    original = Driver(camera, [False, False])
    mapped = Driver(replace(camera, actuator=exclusive_pedals), [False, False])
    a = original.propose(observation(1))
    b = mapped.propose(observation(1))
    assert a == original.pending.proposal == mapped.pending.proposal
    assert b == exclusive_pedals(a) and a != b
    torch.testing.assert_close(original.pending.hidden, mapped.pending.hidden)
    original.confirm(a)
    actual = (b[0] / 2, b[1], b[2], b[3])
    mapped.confirm(actual)
    mapped.propose(observation(2))
    torch.testing.assert_close(mapped.pending.window.actions[0], torch.tensor(actual))


def test_completed_student(tmp_path: Path) -> None:
    """Allow only the recorded prompt, camera and simulation of the selected run."""
    path = Path("experiments/101-frozen-driving/train.toml")
    plan = Plan.load(path, "skill", True)
    summary = tmp_path / "summary"
    summary.mkdir()
    save(
        summary / "run.json",
        {"run_id": tmp_path.name, "status": "success", "git_sha": "pinned"},
    )
    save(
        summary / "config.json",
        {
            "variant": "skill",
            "schedule": {"teacher_probability": plan.schedule.teacher_probability},
            "camera": plan.camera(),
            "simulation": plan.simulation(),
            "demonstrations": {"id": "demo"},
        },
    )
    save(
        summary / "metrics.json",
        {
            "selected": "decoder",
            "sha256": "weights",
            "stages": {"decoder": {"fit": {"sha256": "weights"}}},
        },
    )
    current, source = evaluation_plan(path, tmp_path, True)
    assert current == plan and source["sha256"] == "weights"
    with pytest.raises(ValueError):
        evaluation_plan(path, tmp_path, False)
    with pytest.raises(ValueError, match="intervention"):
        evaluation_plan(path.with_name("autonomous.toml"), tmp_path, True)
    alternate = tmp_path / "net.toml"
    alternate.write_text(f'base = "{path.resolve()}"\nactuation = "net"\n')
    (tmp_path / "skill.txt").write_text(plan.sft.prompt)
    with pytest.raises(ValueError, match="execution mode"):
        evaluation_plan(alternate, tmp_path, True)
    save(summary / "run.json", {"run_id": tmp_path.name, "status": "running"})
    with pytest.raises(ValueError):
        evaluation_plan(path, tmp_path, True)
