"""Probe action information in aligned teacher text with leave-one-clip-out ridge.

The probe has no images, Student hidden states, or free-running generation.
It measures how easily reference wording predicts the expert action.
"""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from rtra_vla.data.schema import Layout, home
from rtra_vla.data.storage import read

WORD = re.compile("[a-z]+")
HISTORY = 4
RIDGE = 10.0


@dataclass(frozen=True)
class Sequence:
    """CPU float64 state [T,6], targets [T,4], and lowercase word sets [T]."""

    state: np.ndarray
    actions: np.ndarray
    words: list[set[str]]


def sequence(frames: list[dict]) -> Sequence:
    """Lag commands within the clip. At t=0 both history and speed change are zero."""
    actions = np.asarray([f["action"] for f in frames], dtype=float)
    speed = np.array([f["speed_mps"] for f in frames], dtype=float)
    previous = np.zeros_like(actions)
    previous[1:] = actions[:-1]
    state = np.column_stack((speed / 10, np.diff(speed, prepend=speed[0]), previous))
    words = [set(WORD.findall(f["decision"].lower())) for f in frames]
    return Sequence(state, actions, words)


def word_features(clip: Sequence, vocab: dict[str, int]) -> np.ndarray:
    """Return CPU float64 [T,2V] current indicators and mean of four prior rows."""
    current = np.zeros((len(clip.words), len(vocab)))
    for i, words in enumerate(clip.words):
        for word in words:
            if word in vocab:
                current[i, vocab[word]] = 1
    history = np.zeros_like(current)
    for lag in range(1, HISTORY + 1):
        history[lag:] += current[:-lag] / HISTORY
    return np.column_stack((current, history))


def predict(train: list[Sequence], test: Sequence, *, text: bool) -> np.ndarray:
    """Fit only on training clips, returning raw float64 [T,4] held-out scores."""
    x = np.vstack([c.state for c in train])
    y = np.vstack([c.actions for c in train])
    query = test.state
    if text:
        counts = Counter(w for c in train for row in c.words for w in row)
        vocab = {
            w: i for i, w in enumerate(sorted(w for w in counts if counts[w] >= 3))
        }
        x = np.column_stack((x, np.vstack([word_features(c, vocab) for c in train])))
        query = np.column_stack((query, word_features(test, vocab)))
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    x -= mean_x
    weights = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ (y - mean_y))
    return (query - mean_x) @ weights + mean_y


def average_precision(y: np.ndarray, score: np.ndarray) -> float | None:
    """Compute non-interpolated AP on binary [T] targets, grouping tied scores."""
    if not y.sum():
        return None
    order = np.argsort(-score)
    end = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    tp = np.cumsum(y[order])[end]
    return float(np.sum(np.diff(tp, prepend=0) * tp / (end + 1)) / tp[-1])


def score_actions(y: np.ndarray, prediction: np.ndarray) -> dict:
    """Use range-clipped MAE for continuous controls, raw rankings for brake and gear."""
    error = np.abs(y[:, :3] - prediction[:, :3].clip([-1, 0, 0], 1))
    return {
        "frames": len(y),
        "steer_mae": float(error[:, 0].mean()),
        "throttle_mae": float(error[:, 1].mean()),
        "brake_mae": float(error[:, 2].mean()),
        "brake_ap": average_precision(y[:, 2], prediction[:, 2]),
        "reverse_ap": average_precision(y[:, 3], prediction[:, 3]),
        "reverse_count": int(y[:, 3].sum()),
    }


def evaluate(clips: list[dict], *, text: bool) -> dict:
    """Hold out each clip exactly once. Keep all frames and control changes separate."""
    parts = [sequence(c["frames"]) for c in clips]
    scores, changes, per_clip = [], [], {}
    for i, test in enumerate(parts):
        prediction = predict(parts[:i] + parts[i + 1 :], test, text=text)
        scores.append(prediction)
        changes.append(np.r_[False, (np.diff(test.actions, axis=0) != 0).any(axis=1)])
        per_clip[clips[i]["clip_id"]] = score_actions(test.actions, prediction)
    y = np.vstack([c.actions for c in parts])
    held_out = np.vstack(scores)
    changed = np.concatenate(changes)
    return {
        "all": score_actions(y, held_out),
        "changed": score_actions(y[changed], held_out[changed])
        if changed.any()
        else None,
        "clips": per_clip,
    }


def main() -> None:
    """Evaluate a verified Mini release with and without reference text features."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    layout = Layout(home(), args.run_id)
    clips = read(layout.dataset / "accepted.jsonl")
    if len(clips) < 2 or len({c["clip_id"] for c in clips}) != len(clips):
        parser.error("Expected at least two distinct clips without duplicates")
    result = {
        "run_id": args.run_id,
        "state": evaluate(clips, text=False),
        "state_text": evaluate(clips, text=True),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
