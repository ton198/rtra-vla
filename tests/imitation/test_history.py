"""Test inference controls on identical camera histories and a tiny native Qwen.

Only completed decision positions can be absent from the no-text condition.
"""

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

pytest.importorskip("carla")
from transformers import GenerationConfig

from rtra_vla.data.storage import lines
from rtra_vla.imitation.history import history_delta
from rtra_vla.imitation.policy import QwenSampler
from tests.imitation.test_policy import camera_fixture, observation


@pytest.mark.parametrize("width", [10, 32, 64])
def test_omit_only_prior_text(width: int) -> None:
    """Change prior text, then a receipt and a prior image, and check which affect hK."""
    camera = replace(camera_fixture(), frames=3, decision_tokens=width)
    independent = replace(camera, history_text=False)
    first = camera.decide([[]], [observation(1)])[0]
    control = independent.decide([[]], [observation(1)])[0]
    torch.testing.assert_close(first.hidden, control.hidden, rtol=0, atol=0)
    first.window.actions[-1] = torch.tensor([0.05, 0.4, 0, 0])
    second = camera.decide([[first]], [observation(2)])[0]
    past = [first, second]
    now = observation(3)
    normal = camera.decide([past], [now])[0]
    actual = independent.decide([past], [now])[0]
    assert actual.window.decisions.shape == (3, width)
    assert torch.equal(normal.window.actions, actual.window.actions)
    assert actual.window.speeds == normal.window.speeds
    for d in past:
        d.window.decisions[-1].fill_(45)
    normal_changed = camera.decide([past], [now])[0]
    omitted = independent.decide([past], [now])[0]
    assert not torch.equal(normal.hidden, normal_changed.hidden)
    torch.testing.assert_close(omitted.hidden, actual.hidden, rtol=0, atol=0)
    second.window.actions[-1, 0] = -1
    changed = independent.decide([past], [now])[0]
    assert not torch.equal(changed.hidden, omitted.hidden)
    other = independent.decide([[]], [observation(140)])[0]
    first_image = replace(first, images=other.images)
    different = independent.decide([[first_image, second]], [now])[0]
    assert not torch.equal(changed.hidden, different.hidden)
    with pytest.raises(ValueError, match="inference only"):
        independent.replay([actual])


def test_compare_history(tmp_path: Path) -> None:
    """Count changed text separately from actions and reject shifted or unpaired replays."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first = {"frame": 20, "history": 1, "tokens": [10] * 10, "student": [0, 0.5, 0, 0]}
    second = {**first, "frame": 21, "history": 2}
    lines(a / "teacher.jsonl", [first, second])
    with pytest.raises(ValueError, match="same nonempty"):
        history_delta(a, b)
    lines(
        b / "teacher.jsonl",
        [{**first, "request": first["student"]}, {**second, "tokens": [1] * 10}],
    )
    assert history_delta(a, b) == {
        "first_frames": 1,
        "changed": 1,
        "changed_actions": 0,
        "with_history": 1,
    }
    lines(b / "teacher.jsonl", [first, {**second, "student": [0, 0, 1, 0]}])
    assert history_delta(a, b)["changed_actions"] == 1
    lines(b / "teacher.jsonl", [{**first, "student": [0, 0, 0, 0]}, second])
    with pytest.raises(ValueError, match="First frame"):
        history_delta(a, b)
    lines(b / "teacher.jsonl", [first, {**second, "frame": 22}])
    with pytest.raises(ValueError, match="Different history"):
        history_delta(a, b)


def test_decision_width() -> None:
    """Long decoding retains the native prefix and replay rejects mismatched widths."""
    camera = camera_fixture()
    with pytest.raises(ValueError, match="positive"):
        replace(camera, decision_tokens=0)
    long = replace(camera, decision_tokens=32)
    first = camera.decide([[]], [observation(1)])[0]
    extended = long.decide([[]], [observation(1)])[0]
    assert torch.equal(first.window.decisions, extended.window.decisions[:, :10])
    with pytest.raises(ValueError, match="consistent"):
        long.decide([[first]], [observation(2)])
    with pytest.raises(ValueError, match="width"):
        long.replay([first])
    torch.testing.assert_close(
        long.replay([extended])[0],
        long.model.head(extended.hidden),
        atol=1e-5,
        rtol=1e-4,
    )


def test_sampled_plain_speed_history() -> None:
    """Seeded h32 sampling ignores altered earlier replies while preserving both receipts."""

    prompt = (
        Path("experiments/101-frozen-driving/driving_decision.txt").read_text().strip()
    )
    base = camera_fixture().with_prompt(prompt, plain_speed=True)
    config = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    full, omitted = [
        replace(
            base,
            decision_tokens=32,
            history_text=history,
            sampler=QwenSampler(config, torch.device("cpu"), 42),
        )
        for history in (True, False)
    ]
    obs = [observation(1), observation(2)]
    past = full.decide([[], []], obs)
    other = omitted.decide([[], []], obs)
    for i, (a, b) in enumerate(zip(past, other, strict=True)):
        assert torch.equal(a.window.decisions, b.window.decisions)
        assert a.proposal == b.proposal
        b.window.actions[-1] = torch.tensor([0, 0.3 * i, 0.2 * (1 - i), 0])
    last = [observation(3), observation(4)]
    repeated = replace(omitted, sampler=QwenSampler(config, torch.device("cpu"), 42))
    repeated.decide([[], []], obs)
    original = omitted.decide([[d] for d in other], last)
    for d in other:
        d.window.decisions[-1].fill_(45)
    altered = repeated.decide([[d] for d in other], last)
    for a, b, d in zip(original, altered, other, strict=True):
        assert torch.equal(a.window.decisions[-1], b.window.decisions[-1])
        assert torch.equal(a.window.actions[0], d.window.actions[-1])
        assert a.proposal == b.proposal
