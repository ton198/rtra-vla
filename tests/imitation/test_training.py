"""Verify action-only optimization, readback, common demonstrations and split checks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("carla")

from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import lines, save
from rtra_vla.imitation.config import Plan
from rtra_vla.imitation.episodes import compare, replay_demonstrations
from rtra_vla.imitation.policy import Driver
from rtra_vla.imitation.training import Budget, Sample, fingerprint, fit, restore
from rtra_vla.planner.course import syllabus
from tests.imitation.test_policy import camera_fixture, observation

CONFIG = Path("experiments/101-frozen-driving/train.toml")


def test_schedule() -> None:
    """Prompt is the only student difference. Reject adapters and invalid stage orders."""
    a = Plan.load(CONFIG, "original", False)
    b = Plan.load(CONFIG, "skill", False)
    assert a.simulation() == b.simulation()
    assert a.sft.prompt != b.sft.prompt and replace(a.sft, prompt=b.sft.prompt) == b.sft
    assert "Do not overthink" in b.sft.prompt
    assert a.sft.rank == b.sft.rank == 0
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
