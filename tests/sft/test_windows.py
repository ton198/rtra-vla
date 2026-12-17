"""Exercise release pins and deterministic clip boundaries without a network or GPU."""

from pathlib import Path

import pytest

pytest.importorskip("torch")

from rtra_vla.data.schema import ACTION_ORDER, Layout
from rtra_vla.data.storage import lines
from rtra_vla.data.tokenization import BUDGET, MODEL, REVISION, SHA256
from rtra_vla.sft.windows import split_windows


def release(root: Path, name: str, clip: str, ids: list[int]) -> None:
    """Publish a synthetic release with the same TCP and tokenizer contract."""
    folder = Layout(root, name).dataset
    folder.mkdir(parents=True)
    pin = {"model": MODEL, "revision": REVISION, "sha256": SHA256, "budget": BUDGET}
    lines(
        folder / "manifest.jsonl",
        [{"clip_id": clip, "tokenizer": pin, "action_order": ACTION_ORDER}],
    )
    frames = [
        {
            "frame_id": f"{i:05d}",
            "rgb_front": f"{i}.jpg",
            "speed_mps": -0.01,
            "expert_action_index": 6,
            "decision_ids": [i] * 10,
            "action": [0.1, 0.7, 0.0, 0.0],
        }
        for i in ids
    ]
    lines(folder / "accepted.jsonl", [{"clip_id": clip, "frames": frames}])


def test_release_order_and_tail(tmp_path: Path) -> None:
    """Every label survives exactly once and batches never split a clip across sets."""
    for key in ("a", "b", "c"):
        release(tmp_path, key, key, list(range(10, 19)))
    train, val = split_windows(tmp_path, ["a", "b", "c"], 8, 42, 1)
    train2, val2 = split_windows(tmp_path, ["c", "a", "b"], 8, 42, 1)
    assert [w.clip for w in train] == [w.clip for w in train2]
    assert [w.clip for w in val] == [w.clip for w in val2]
    assert not {w.clip for w in train} & {w.clip for w in val}
    assert [w.start for w in val] == [10, 18]
    assert val[-1].decisions.tolist() == [[18] * 10]
    assert len(train) == 4 and sum(len(w.images) for w in train + val) == 27
    assert val[-1].images == [Layout(tmp_path, val[-1].clip).dataset / "18.jpg"]


def test_duplicate_or_gap_fails(tmp_path: Path) -> None:
    """Reject mixed duplicate releases and nonadjacent frame histories."""
    release(tmp_path, "a", "clip", [1, 2])
    release(tmp_path, "b", "clip", [1, 2])
    release(tmp_path, "c", "other", [1, 3])
    with pytest.raises(ValueError, match="Duplicate"):
        split_windows(tmp_path, ["a", "b"], 8, 42, 1)
    with pytest.raises(ValueError, match="Non-contiguous"):
        split_windows(tmp_path, ["a", "c"], 8, 42, 1)
