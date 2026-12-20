"""Test action-only transfer across camera prompts and joint learning at h32.

Use a tiny native Qwen on CPU. The real CARLA course is run separately.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("carla")

from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import save
from rtra_vla.imitation.config import Plan, WarmStart
from rtra_vla.imitation.experiment import initialize_student
from rtra_vla.imitation.policy import HistoryDropout
from rtra_vla.imitation.training import (
    Budget,
    Sample,
    action_state,
    fingerprint,
    fit,
    moving_brake,
    restore,
)
from tests.imitation.test_policy import camera_fixture, observation

CONFIG = Path("experiments/101-frozen-driving/continuation.toml")


def test_continuation_inputs() -> None:
    """Keep the observation-only framing, use h32, and suppress the inherited logit reset."""
    plan = Plan.load(CONFIG, "focused", False)
    control = Plan.load(CONFIG.with_name("observations.toml"), "focused", False)
    assert plan.simulation() == control.simulation()
    assert plan.camera() == control.camera() | {
        "prompt": control.sft.prompt.replace("10 English tokens", "32 English tokens"),
        "budget": 32,
    }
    assert plan.frame_question is None
    assert plan.schedule.initial_logits is None
    assert plan.pre_joint_stage == "initial"
    assert control.pre_joint_stage == "decoder"
    with pytest.raises(ValueError):
        WarmStart("../other", "0" * 64)
    with pytest.raises(ValueError):
        WarmStart("other", "")


def test_pinned_transfer_and_joint_fit(tmp_path: Path) -> None:
    """Verify legacy tensor transfer, nonzero gradients on both sides, and strict reload."""
    plan = Plan.load(CONFIG, "focused", True)
    source = tmp_path / "source"
    summary = source / "summary"
    summary.mkdir(parents=True)
    (source / "checkpoints").mkdir()
    checkpoint = source / "checkpoints/student.pt"
    old = camera_fixture()
    state = action_state(old, "previous prompt")
    del state["decision_tokens"]
    state["frame_question"] = "old question"
    torch.save(state, checkpoint)
    digest = sha256(checkpoint)
    before = fingerprint(old.model)
    save(
        summary / "run.json",
        {"status": "success", "run_id": "source", "git_sha": "test"},
    )
    save(
        summary / "config.json",
        {
            "camera": plan.camera()
            | {
                "budget": 10,
                "prompt": "previous prompt",
                "frame_question": "old question",
            },
            "demonstrations": {"id": "teacher"},
        },
    )
    save(
        summary / "metrics.json",
        {
            "selected": "online-2",
            "sha256": digest,
            "stages": {"online-2": {"fit": {"sha256": digest, "parameters": before}}},
        },
    )
    start = WarmStart("source", digest)
    plan = replace(plan, schedule=replace(plan.schedule, warm_start=start))
    camera = replace(camera_fixture(), decision_tokens=32)
    with torch.no_grad():
        camera.model.action_type.zero_()
        camera.model.project[0].weight.zero_()
        camera.model.head[-1].weight.zero_()
    assert all(fingerprint(camera.model)[side] != before[side] for side in before)
    with pytest.raises(ValueError, match="width"):
        restore(checkpoint, digest, camera, "previous prompt")
    meta = initialize_student(camera, plan, tmp_path)
    assert meta["parameters"] == before == fingerprint(camera.model)
    first = camera.decide([[]], [observation(1)])[0]
    first.window.actions[-1] = torch.tensor([0.1, 0.4, 0, 0])
    second = camera.decide([[first]], [observation(2)])[0]
    assert second.window.decisions.shape == (2, 32)
    out = tmp_path / "joint.pt"
    report = fit(
        camera,
        [Sample("road", second, (0.0, 0.0, 0.75, 0.0))],
        plan.schedule.joint,
        np.random.default_rng(42),
        1.0,
        out,
        plan.sft.prompt,
    )
    assert report["initial_parameters"] == before
    assert report["encoder_gradient"] > 0 and report["head_gradient"] > 0
    assert report["backbone_gradients"] == 0
    assert all(report["parameters"][k] != before[k] for k in before)
    restore(out, report["sha256"], camera, plan.sft.prompt)
    with pytest.raises(ValueError, match="width"):
        restore(out, report["sha256"], old, plan.sft.prompt)
    # An explicit stage can differ from the student chosen by the old training run.
    (source / "checkpoints/online-1.pt").write_bytes(checkpoint.read_bytes())
    save(
        summary / "metrics.json",
        {
            "selected": "online-2",
            "sha256": "a" * 64,
            "stages": {"online-1": {"fit": {"sha256": digest, "parameters": before}}},
        },
    )
    pinned = replace(
        plan,
        schedule=replace(plan.schedule, warm_start=replace(start, stage="online-1")),
    )
    origin = initialize_student(camera, pinned, tmp_path)
    assert origin["selected"] == "online-1" and origin["source_selection"] == "online-2"
    assert fingerprint(camera.model) == before
    save(
        summary / "metrics.json",
        {
            "selected": "online-2",
            "sha256": digest,
            "stages": {"online-2": {"fit": {"sha256": digest, "parameters": before}}},
        },
    )
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        initialize_student(camera, plan, tmp_path)


def test_sampling_plan() -> None:
    """Opt into snapshot decoding without changing the h32 weights or observation contract."""
    control = Plan.load(CONFIG, "focused", False)
    sampled = Plan.load(CONFIG.with_name("sampling.toml"), "focused", False)
    assert control.schedule.decoding == "greedy"
    assert sampled == replace(
        control, schedule=replace(control.schedule, decoding="qwen")
    )
    with pytest.raises(ValueError, match="Decoding"):
        replace(sampled.schedule, decoding="unknown")


def test_decision_training_plan() -> None:
    """Use the sampled h32 decision prompt as written and pin the evaluated checkpoint."""
    plan = Plan.load(CONFIG.with_name("decision_training.toml"), "focused", False)
    assert (
        plan.sft.prompt == CONFIG.with_name("driving_decision.txt").read_text().strip()
    )
    assert plan.camera()["speed_format"] == "plain"
    assert plan.camera()["budget"] == 32 and plan.schedule.decoding == "qwen"
    assert plan.schedule.warm_start.stage == "online-1"
    assert plan.schedule.initial_logits is None and plan.frame_question is None
    for patch in ({"history_dropout": 1.01}, {"brake_weight": 0.0}, {"plain_speed": 1}):
        with pytest.raises(ValueError):
            replace(plan.schedule, **patch)
    with pytest.raises(ValueError, match="stage"):
        replace(plan.schedule.warm_start, stage="../student")


def test_dropped_reply_replay(tmp_path: Path) -> None:
    """Match h32 logits under mixed masks, keep receipts and upweight only moving braking."""
    base = replace(camera_fixture(), frames=3, decision_tokens=32)
    camera = base.with_prompt("drive", plain_speed=True)
    collector = replace(camera, dropout=HistoryDropout(0.5, np.random.default_rng(2)))
    past = []
    for i in range(3):
        d = collector.decide([past], [observation(i)])[0]
        d.window.actions[-1] = torch.tensor([0.01, 0.2, 0.0, 0.0])
        past.append(d)
    assert [d.omitted_replies for d in past] == [(), (0,), (0,)]
    actual = camera.replay(past)
    expected = camera.model.head(torch.stack([d.hidden for d in past]))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    past[-1].window.decisions[0].fill_(45)
    torch.testing.assert_close(camera.replay(past), actual, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError, match="earlier"):
        camera.replay([replace(past[-1], omitted_replies=(2,))])
    samples = [Sample("clip", d, (0.0, 0.0, 0.4, 0.0)) for d in past]
    assert [moving_brake(s) for s in samples] == [False, True, True]
    path = tmp_path / "joint.pt"
    report = fit(
        camera,
        samples,
        Budget(3, 8, 0.001, 0.001),
        np.random.default_rng(8),
        1.0,
        path,
        "drive",
        brake_weight=2.0,
    )
    assert report["moving_brake_frames"] == 2 and report["omitted_replies"] == 2
    assert 0 < report["weighted_brake_draws"] <= 24
    assert report["head_gradient"] > 0 and report["encoder_gradient"] > 0
    with pytest.raises(ValueError, match="Speed format"):
        restore(path, report["sha256"], base, "drive")
    restore(path, report["sha256"], camera, "drive")
