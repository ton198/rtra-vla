"""Verify action-only optimization, readback, common demonstrations and split checks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("carla")

from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import lines, save
from rtra_vla.expert.course import syllabus
from rtra_vla.imitation.config import Plan
from rtra_vla.imitation.episodes import compare, replay_demonstrations
from rtra_vla.imitation.policy import Driver
from rtra_vla.imitation.training import (
    Budget,
    Sample,
    fingerprint,
    fit,
    initialize_output,
    restore,
)
from tests.imitation.test_policy import camera_fixture, observation

CONFIG = Path("experiments/001-frozen-driving/train.toml")


def test_schedule() -> None:
    """Prompt is the only student difference. Reject adapters and invalid stage orders."""
    a = Plan.load(CONFIG, "original", False)
    b = Plan.load(CONFIG, "skill", False)
    assert a.simulation() == b.simulation()
    assert a.prompt != b.prompt and a.model == b.model
    assert "Do not overthink" in b.prompt
    assert a.camera()["rank"] == b.camera()["rank"] == 0
    assert a.schedule == b.schedule
    with pytest.raises(ValueError):
        replace(a.schedule, teacher_probability=[0.0, 0.25])
    with pytest.raises(ValueError):
        replace(a.schedule, joint=a.schedule.warmup)
    with pytest.raises(ValueError):
        Budget(1, 0, 0.001, 0)
    with pytest.raises(ValueError):
        Plan.load(CONFIG, "typo", False)


def test_fit(tmp_path: Path) -> None:
    """Freeze exactly the intended weights during warmup and restore a complete student."""
    camera = camera_fixture()
    driver = Driver(camera, [True, False, False])
    for i in range(3):
        driver.propose(observation(i))
        driver.confirm((0, 0, 0.1, 0))
    samples = [Sample("episode", d, (0.1, 0.75, 0, 0)) for d in driver.history]
    before = fingerprint(camera.model)
    frozen = {k: t.clone() for k, t in camera.model.base.state_dict().items()}
    rng = np.random.default_rng(24)
    head = tmp_path / "head.pt"
    initial = fit(camera, samples, Budget(30, 8, 0.005, 0), rng, 1.0, head, "drive")
    assert initial["end"]["mse"] < initial["start"]["mse"]
    assert initial["encoder_gradient"] == 0
    assert initial["parameters"]["encoder"] == before["encoder"]
    assert initial["parameters"]["decoder"] != before["decoder"]
    joint = fit(
        camera,
        samples,
        Budget(4, 4, 0.001, 0.001),
        rng,
        1.0,
        tmp_path / "joint.pt",
        "drive",
    )
    assert joint["encoder_gradient"] > 0 and joint["head_gradient"] > 0
    assert joint["parameters"]["encoder"] != before["encoder"]
    assert joint["initial_parameters"] == initial["parameters"]
    assert all(
        torch.equal(t, camera.model.base.state_dict()[k]) for k, t in frozen.items()
    )
    restore(head, initial["sha256"], camera, "drive")
    assert fingerprint(camera.model) == initial["parameters"]
    with pytest.raises(ValueError):
        restore(head, initial["sha256"], camera, "wrong")
    with pytest.raises(ValueError):
        restore(head, "corrupt", camera, "drive")


def test_paired_replay(tmp_path: Path) -> None:
    """Check exact images, receipts, hidden targets and rejection of a switched split."""
    camera = camera_fixture()
    camera.collate.processor.tokenizer.decode = str
    course = Plan.load(CONFIG, "demonstrate", True).pilot.course
    exercises = syllabus(course, False)[:1]
    name = "0-straight"
    source = tmp_path / "artifacts" / "train"
    source.mkdir(parents=True)
    rgb = source / f"{name}.npy"
    labels = source / f"{name}.jsonl"
    np.save(rgb, np.zeros((3, 4, 4, 3), dtype=np.uint8))
    cmd = [0.0, 0.35, 0.0, 0.0]
    receipt = [0.0, 0.349, 0.0, 0.0]
    lines(
        labels,
        [
            {
                "frame": i,
                "next_frame": i + 1,
                "speed_mps": 1.0,
                "teacher_controlled": True,
                "command": cmd,
                "teacher": cmd,
                "executed": receipt,
            }
            for i in range(3)
        ],
    )
    (tmp_path / "summary").mkdir()
    save(
        tmp_path / "summary" / "metrics.json",
        {
            "train": {
                "files": {
                    name: {"steps": 3, "labels": sha256(labels), "rgb": sha256(rgb)}
                }
            }
        },
    )
    result = replay_demonstrations(
        camera, tmp_path, "train", [0], exercises, tmp_path / "first"
    )
    assert compare(result)["frames"] == 3
    assert result[1].teacher == tuple(cmd)
    assert result[1].decision.window.actions[0].tolist() == pytest.approx(receipt)
    with pytest.raises(ValueError):
        replay_demonstrations(
            camera, tmp_path, "train", [74], exercises, tmp_path / "wrong"
        )
    labels.write_text("changed")
    with pytest.raises(ValueError):
        replay_demonstrations(
            camera, tmp_path, "train", [0], exercises, tmp_path / "changed"
        )


def test_steady_schedule() -> None:
    """A controlled optimizer change keeps raw actuation, prompt and update budgets fixed."""
    control = Plan.load(CONFIG, "skill", False)
    tuned = Plan.load(CONFIG.with_name("steady.toml"), "skill", False)
    assert tuned.simulation() == control.simulation()
    assert tuned.camera() == control.camera()
    assert tuned.schedule.actuation == control.schedule.actuation == "raw"
    assert control.schedule.initial_logits is None
    for key in ("warmup", "joint", "aggregate"):
        old = getattr(control.schedule, key)
        new = getattr(tuned.schedule, key)
        assert replace(new, end_ratio=1) == old
        assert old.multiplier(old.updates - 1) == new.multiplier(0) == 1
        assert new.multiplier(new.updates - 1) == pytest.approx(0.025)
        assert (
            new.multiplier(0)
            > new.multiplier(new.updates // 2)
            > new.multiplier(new.updates - 1)
        )
        with pytest.raises(IndexError):
            new.multiplier(new.updates)
    with pytest.raises(ValueError):
        replace(control.schedule, actuation="controller")
    with pytest.raises(ValueError):
        replace(control.schedule, initial_logits=[float("nan")] * 4)
    with pytest.raises(ValueError):
        replace(control.schedule.warmup, end_ratio=1.01)
    model = camera_fixture().model
    before = fingerprint(model)
    logits = tuned.schedule.initial_logits
    initialize_output(model, logits)
    torch.testing.assert_close(
        model.head(torch.randn(3, 32)), torch.tensor(logits).expand(3, -1)
    )
    assert before["encoder"] == fingerprint(model)["encoder"]
    assert all(p.requires_grad for p in model.head.parameters())


@pytest.mark.parametrize("smoke", [True, False])
def test_student_collection_only(smoke: bool, tmp_path: Path) -> None:
    """Change just the takeover probabilities and reject recursive configuration errors."""
    steady = CONFIG.with_name("steady.toml")
    solo = CONFIG.with_name("autonomous.toml")
    for variant in ("original", "skill", "focused"):
        base = Plan.load(steady, variant, smoke)
        actual = Plan.load(solo, variant, smoke)
        assert base.schedule.teacher_probability[0] > 0
        assert actual == replace(
            base, schedule=replace(base.schedule, teacher_probability=[0.0, 0.0])
        )
    left, right = tmp_path / "left.toml", tmp_path / "right.toml"
    left.write_text('base = "right.toml"')
    right.write_text('base = "left.toml"')
    with pytest.raises(ValueError, match="Circular"):
        Plan.load(left, "original", smoke)


def test_shared_expert_course() -> None:
    """Use the same training and held-out roads and keep existing expert checkpoints resolvable."""
    from rtra_vla.expert.experiment import Schedule
    from rtra_vla.sim.config import Pilot

    expert = Schedule.load(Path("configs/expert/train.toml"))
    plan = Plan.load(CONFIG.with_name("decision_training.toml"), "focused", False)
    assert expert.topic == "000-planner"
    assert Path(plan.schedule.teacher).parts[:2] == ("runs", expert.topic)
    assert Pilot.load(Path(expert.curriculum)) == plan.pilot
    assert plan.model.frames == 8 and plan.schedule.decision_tokens == 32
    assert plan.schedule.clip_norm == 1.0


def test_archived_teacher_contract() -> None:
    """Only the planner directory can change when reusing a simulation manifest."""
    plan = Plan.load(CONFIG.with_name("decision_training.toml"), "focused", False)
    recorded = plan.simulation()
    recorded["teacher"] = recorded["teacher"].replace("000-planner", "006-planner")
    assert plan.matches_simulation(recorded)
    assert not plan.matches_simulation(recorded | {"teacher_sha256": "0" * 64})
    assert not plan.matches_simulation(recorded | {"teacher": "runs/006-planner/other"})
    assert not plan.matches_simulation(recorded | {"dt": 0})
