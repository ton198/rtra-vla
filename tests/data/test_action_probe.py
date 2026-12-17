"""Exercise causal feature boundaries and scoring of the offline Mini action probe.

Small in-memory sequences avoid any dependency on archived teacher sessions.
"""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def probe() -> SimpleNamespace:
    """Load the experiment's public functions without changing import paths."""
    script = Path("experiments/001-data-pipeline/action_probe.py")
    return SimpleNamespace(**runpy.run_path(str(script)))


def test_features_use_prefix_only(probe: SimpleNamespace) -> None:
    """Exclude current control, future text and any history preceding the clip."""
    frames = [
        {"action": [0, 1, 0, 0], "speed_mps": 1, "decision": "Watch ahead"},
        {"action": [0, 0, 1, 0], "speed_mps": 3, "decision": "Wait here"},
        {"action": [0.1, 0.5, 0, 1], "speed_mps": 0, "decision": "Still clear"},
    ]
    clip = probe.sequence(frames)
    np.testing.assert_allclose(clip.state[0], [0.1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(clip.state[1], [0.3, 2, 0, 1, 0, 0])
    words = probe.word_features(clip, {"watch": 0, "wait": 1, "clear": 2})
    np.testing.assert_allclose(words[1], [0, 1, 0, 0.25, 0, 0])
    assert not words[0, 3:].any()


def test_held_out_target_not_used(probe: SimpleNamespace) -> None:
    """The same observable input gives identical predictions with a different last action."""
    frame = {"action": [0, 1, 0, 0], "speed_mps": 1, "decision": "Wait here"}
    other = frame | {"action": [0, 0, 1, 0]}
    train = [probe.sequence([frame, other, frame, other])]
    a = probe.predict(train, probe.sequence([frame]), text=True)
    b = probe.predict(train, probe.sequence([other]), text=True)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (1, 4)


def test_precision_ties_and_no_positives(probe: SimpleNamespace) -> None:
    """Group tied ranks and omit undefined average precision for zero positives."""
    y = np.array([1, 0, 1])
    assert probe.average_precision(y, np.array([1, 1, 1])) == pytest.approx(2 / 3)
    assert probe.average_precision(y, np.array([3, 1, 2])) == 1
    assert probe.average_precision(np.zeros(3), y) is None


def test_independent_folds(probe: SimpleNamespace) -> None:
    """With opposed constant targets, each fold predicts the other clip's action."""
    a = {"action": [0, 1, 0, 0], "speed_mps": 1, "decision": "First"}
    b = {"action": [0, 0, 1, 0], "speed_mps": 1, "decision": "Second"}
    clips = [{"clip_id": "A", "frames": [a] * 4}, {"clip_id": "B", "frames": [b] * 4}]
    scores = probe.evaluate(clips, text=True)
    assert scores["all"]["frames"] == 8
    assert scores["all"]["brake_mae"] == 1
    assert scores["all"]["reverse_ap"] is None
    assert scores["changed"] is None
