"""Check camera causality, exclusive controls, receipt feedback and real gradient updates."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("carla")
from transformers import Qwen2VLImageProcessor

from rtra_vla.data.sources import sha256
from rtra_vla.distill.experiment import restore_student
from rtra_vla.distill.student import (
    ActionAdapter,
    Features,
    LearnerDriver,
    features,
    supervision,
)
from rtra_vla.distill.training import Replay, archive_episode
from rtra_vla.rl.online import Readout, frame_window
from rtra_vla.sft.windows import Collator
from rtra_vla.sim.interface import Observation
from tests.qwen import tiny_model
from tests.sim.test_online import Tokenizer


def test_student_feedback() -> None:
    """Execute the real tiny Qwen decoder and commit actual controls even on teacher steps."""
    proc = SimpleNamespace(
        tokenizer=Tokenizer(),
        image_processor=Qwen2VLImageProcessor(patch_size=2),
        image_token_id=60,
    )
    model = tiny_model().eval().requires_grad_(False)
    adapter = ActionAdapter(model.action_type.numel())
    driver = LearnerDriver(
        model, Collator(proc, "drive", 4, 4), 2, adapter, [True, False, False]
    )
    obs = Observation(Image.new("RGB", (4, 4)), 3.0, 5)
    assert driver.propose(obs) is None
    with pytest.raises(RuntimeError):
        driver.propose(obs)
    receipt = (0.2, 0, 0.6, 0)
    driver.confirm(receipt)
    action = driver.propose(obs)
    assert action[1] * action[2] == 0 and action[3] == 0
    torch.testing.assert_close(driver.history[-1].actions[0], torch.tensor(receipt))
    assert driver.inputs[-1].state[4].item() == pytest.approx(-0.6)
    driver.confirm(action)
    driver.propose(obs)
    assert driver.history[-1].decisions.shape == (2, 10)
    assert driver.history[-1].start == 1
    assert torch.equal(
        driver.history[-1].decisions[0], driver.history[-2].decisions[-1]
    )


def test_causal_features() -> None:
    """Current reserve slots cannot leak target actions or placeholder tokens to the head."""
    obs = Observation(Image.new("RGB", (10, 8)), 2.0, 10)
    window = frame_window("camera", [], obs, 8)
    state = Readout(torch.zeros(10), torch.randn(16), (0.1, 0.8, 0.2, 0.0))
    a = features(window, state)
    window.actions.fill_(1)
    window.decisions.fill_(13)
    b = features(window, state)
    assert torch.equal(a.state, b.state)
    inputs = Features.stack([a, b], torch.device("cpu"))
    assert inputs.crops.shape == (2, 6, 64, 160)
    pred = ActionAdapter(16).eval()(inputs)
    torch.testing.assert_close(pred[:, :2], torch.tensor([[0.1, 0.6], [0.1, 0.6]]))


def test_aggregation() -> None:
    """Fit a stopped-lead target, check the pedals change and reject inconsistent labels."""
    torch.manual_seed(6)
    model = ActionAdapter(32)
    image = Image.new("RGB", (24, 16))
    readout = Readout(torch.zeros(10), torch.randn(32), (0.1, 0.6, 0, 0))
    sample = features(
        frame_window("camera", [], Observation(image, 2.0, 42), 2), readout
    )
    row = {
        "teacher": [0, 0, 0.7, 0],
        "target": {"gap": 3.0, "lead_speed": 0},
        "alignment": {"right_m": 0, "heading": 0},
    }
    replay = Replay()
    with pytest.raises(ValueError):
        replay.add([sample], [])
    with pytest.raises(ValueError):
        supervision(dict(row, teacher=[0, 1, 1, 0]))
    replay.add([sample], [row])
    metrics = replay.update(
        model,
        torch.optim.AdamW(model.parameters(), lr=0.002),
        30,
        2,
        np.random.default_rng(8),
    )
    assert metrics["last_loss"] < metrics["initial_loss"]
    assert model(Features.stack([sample], torch.device("cpu")))[0, 1].item() < 0


def test_restore_student(tmp_path: Path) -> None:
    """Warm starts match a pinned student exactly and refuse a changed teacher or file."""
    checkpoint = tmp_path / "student.pt"
    source = ActionAdapter(16)
    student = ActionAdapter(16)
    torch.save(
        {
            "weights": source.state_dict(),
            "actor_sha256": "base",
            "teacher_sha256": "teacher",
        },
        checkpoint,
    )
    checksum = sha256(checkpoint)
    restore_student(student, checkpoint, checksum, "base", "teacher")
    torch.testing.assert_close(source.state_dict(), student.state_dict())
    with pytest.raises(ValueError):
        restore_student(student, checkpoint, checksum, "base", "other")
    with pytest.raises(ValueError):
        restore_student(student, checkpoint, "wrong", "base", "teacher")


def test_separate_evidence(tmp_path: Path) -> None:
    """Archive inputs only on training roads and raw camera evidence only in evaluation."""
    train = tmp_path / "round-1"
    eval_dir = tmp_path / "evaluation"
    train.mkdir()
    eval_dir.mkdir()
    frame = Image.new("RGB", (24, 16))
    sample = Features(
        torch.zeros(6, 64, 160, dtype=torch.uint8), torch.randn(16), torch.zeros(10)
    )
    driver = SimpleNamespace(inputs=[sample], history=[SimpleNamespace(images=[frame])])
    archive_episode(driver, train, "case", True)
    archive_episode(driver, eval_dir, "case", False)
    train_features = torch.load(train / "case-features.pt", weights_only=True)
    assert torch.equal(train_features["hidden"][0], sample.hidden)
    assert not list(eval_dir.glob("*.pt"))
    assert not list(train.rglob("*.jpg"))
    assert (eval_dir / "case" / "0000.jpg").is_file()
