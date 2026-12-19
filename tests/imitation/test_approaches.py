"""Test real-control pairing contracts with small in-memory command and image fixtures.

The smoke run checks the CARLA server. These tests check the causal camera path,
label assignment, paired sampling and differentiable loss without starting it.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("carla")

from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import lines, save
from rtra_vla.imitation.approaches import (
    CommandReplay,
    approaches,
    check_prefix,
    paired_replay,
)
from rtra_vla.imitation.config import Plan
from rtra_vla.imitation.episodes import replay_demonstrations
from rtra_vla.imitation.pedals import pedal_difference_loss
from rtra_vla.imitation.training import Budget, MatchedPairs, deterministic_kernels, fit
from rtra_vla.planner.course import syllabus
from tests.imitation.test_policy import camera_fixture, observation

CONFIG = Path("experiments/101-frozen-driving/paired.toml")


def _rows(frame: int, far: bool, original: bool) -> list[dict]:
    """Supply one short prefix with commands locked to the first of the two drives."""
    accelerating = [0.0, 0.5, 0.0, 0.0]
    braking = [0.0, 0.0, 0.25, 0.0]
    label = accelerating if far else braking
    command = accelerating if far == original else braking
    return [
        {
            "frame": frame + i,
            "next_frame": frame + i + 1,
            "command": command,
            "executed": command,
            "teacher_controlled": original,
            "teacher": label,
            "speed_mps": 1.0,
            "next_speed_mps": 1.0,
            "target": {"gap": 8 - i / 10 if far else 5 - i / 10},
            "progress_m": 0.1,
            "offset_m": 0.0,
            "collision": False,
            "offroad": False,
        }
        for i in range(8)
    ]


def _write(folder: Path, name: str, ticks: list[dict], color: int) -> dict:
    """Write a small checksummed recording and return its manifest entry."""
    folder.mkdir(parents=True, exist_ok=True)
    rgb = folder / f"{name}.npy"
    labels = folder / f"{name}.jsonl"
    np.save(rgb, np.full((len(ticks), 4, 4, 3), color, np.uint8))
    lines(labels, ticks)
    return {"labels": sha256(labels), "rgb": sha256(rgb), "steps": len(ticks)}


def test_pair_plan() -> None:
    """Use the same model and update budget, with half-batches of action pairs."""
    ordinary = Plan.load(CONFIG.with_name("autonomous.toml"), "focused", False)
    control = Plan.load(CONFIG.with_name("deterministic.toml"), "focused", False)
    paired = Plan.load(CONFIG, "focused", False)
    contrast = Plan.load(CONFIG.with_name("contrast.toml"), "focused", False)
    assert replace(ordinary.schedule, deterministic_updates=True) == control.schedule
    assert replace(control.schedule, pair_weight=0.0) == paired.schedule
    assert replace(paired.schedule, pair_weight=0.5) == contrast.schedule
    assert ordinary.camera() == control.camera() == paired.camera() == contrast.camera()
    assert paired.simulation() == ordinary.simulation()
    variants = approaches(syllabus(paired.pilot.course, False))
    assert [
        (x.original.case.lead_m, x.alternate.case.lead_m, x.ticks) for x in variants
    ] == [(16, 13, 16), (13, 16, 16)]
    for weight in (-1, True, float("nan")):
        with pytest.raises(ValueError):
            replace(paired.schedule, pair_weight=weight)
    with pytest.raises(ValueError):
        replace(paired.schedule, aggregate=replace(paired.schedule.aggregate, batch=6))


def test_matched_prefix() -> None:
    """Require the same applied control and ego state despite a different current target."""
    plan = Plan.load(CONFIG, "focused", True)
    pair = approaches(syllabus(plan.pilot.course, False))[0]
    a, b = _rows(0, True, True), _rows(15, False, False)
    assert check_prefix(a, b, pair) == 0
    replay = CommandReplay(a)
    with pytest.raises(RuntimeError, match="No pending"):
        replay.confirm(tuple(a[0]["executed"]))
    assert replay.propose(observation(1)) == tuple(b[0]["command"])
    with pytest.raises(RuntimeError, match="receipt"):
        replay.propose(observation(2))
    replay.confirm(tuple(b[0]["executed"]))
    replay.propose(observation(2))
    with pytest.raises(ValueError, match="receipts"):
        replay.confirm((0.0, 0.0, 0.25, 0.0))
    with pytest.raises(ValueError, match="Incomplete"):
        check_prefix(a, b[:-1], pair)
    for field, value in [
        ("command", b[0]["teacher"]),
        ("teacher_controlled", True),
        ("speed_mps", 1.01),
        ("target", {"gap": 15.0}),
        ("frame", 92),
        ("executed", b[0]["teacher"]),
        ("collision", True),
    ]:
        with pytest.raises(ValueError):
            check_prefix(a, [{**b[0], field: value}, *b[1:]], pair)


def test_paired_camera(tmp_path: Path) -> None:
    """Use true prior commands on both drives and independent expert labels in the objective."""
    camera = camera_fixture()
    camera.collate.processor.tokenizer.decode = str
    plan = Plan.load(CONFIG, "focused", True)
    exercises = syllabus(plan.pilot.course, False)
    (tmp_path / "summary").mkdir()
    primary = {}
    replay = {}
    for case in approaches(exercises):
        source = "0-" + case.original.case.name
        target = "0-" + case.name
        far = case.original_is_far
        primary[source] = _write(
            tmp_path / "artifacts/train", source, _rows(0, far, True), 6
        )
        replay[target] = _write(
            tmp_path / "artifacts/approaches", target, _rows(20, not far, False), 170
        )
        replay[target]["source"] = source
    save(
        tmp_path / "summary/metrics.json",
        {"train": {"files": primary}, "files": replay},
    )
    originals = replay_demonstrations(
        camera, tmp_path, "train", [0], exercises, tmp_path / "original"
    )
    pairs = paired_replay(
        camera, originals, [0], exercises, tmp_path, tmp_path / "replay"
    )
    assert len(pairs.examples) == 16
    assert pairs.scores["brake_contrast"]["teacher_difference"] == 0.75
    for a, b in pairs.examples:
        assert a.teacher != b.teacher
        assert torch.equal(a.decision.window.actions, b.decision.window.actions)
        assert a.decision.window.speeds == b.decision.window.speeds
        assert not torch.equal(
            a.decision.images[-1].layers, b.decision.images[-1].layers
        )
        assert b.decision.frame == a.decision.frame + 20
    rng = np.random.default_rng(42)
    matched = MatchedPairs(pairs.examples, 0.5)
    sampled = matched.draw(2, rng)
    assert len(sampled) == 4
    assert all(
        x.decision.frame + 20 == y.decision.frame
        for x, y in zip(sampled[::2], sampled[1::2], strict=True)
    )
    result = fit(
        camera,
        originals,
        Budget(4, 8, 0.001, 0.0001),
        rng,
        1.0,
        tmp_path / "paired.pt",
        "drive",
        matched,
    )
    assert result["encoder_gradient"] > 0 and result["head_gradient"] > 0
    assert result["mean_difference_mse"] > 0
    assert result["samples"] == 32 and result["pairs_per_batch"] == 2
    with pytest.raises(ValueError, match="divisible"):
        fit(
            camera,
            originals,
            Budget(2, 6, 0.001, 0),
            rng,
            1.0,
            tmp_path / "invalid.pt",
            "drive",
            matched,
        )
    with pytest.raises(ValueError, match="road set"):
        paired_replay(camera, originals, [74], exercises, tmp_path, tmp_path / "bad")
    with pytest.raises(ValueError, match="controls"):
        paired_replay(
            camera,
            originals[:1]
            + [replace(x, teacher=(0.0, 0.0, 0.0, 0.0)) for x in originals[1:]],
            [0],
            exercises,
            tmp_path,
            tmp_path / "wrong-label",
        )


def test_pedal_contrast() -> None:
    """Check signs, scaling and gradients without supervising steering or reverse."""
    raw = torch.zeros(2, 4, requires_grad=True)
    targets = torch.tensor([[0.0, 0.5, 0.0, 0.0], [0.0, 0.0, 0.25, 0.0]])
    loss = pedal_difference_loss(raw, targets)
    assert loss.item() == pytest.approx(0.625)
    loss.backward()
    assert torch.all(raw.grad[:, [0, 3]] == 0)
    assert raw.grad[0, 1] < 0 < raw.grad[1, 1]
    assert raw.grad[1, 2] < 0 < raw.grad[0, 2]
    with pytest.raises(ValueError, match="pairs"):
        pedal_difference_loss(raw[:1], targets[:1])


def test_deterministic_scope() -> None:
    """Restore the original PyTorch kernel policy even if fitting raises."""
    initial = torch.get_deterministic_debug_mode()
    with pytest.raises(RuntimeError, match="probe"), deterministic_kernels(True):
        assert torch.are_deterministic_algorithms_enabled()
        raise RuntimeError("probe")
    assert torch.get_deterministic_debug_mode() == initial
