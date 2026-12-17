"""Exercise the Mini prompt comparison CLI on aligned and mismatched toy releases.

The export pipeline tests cover token encoding and original JPEG validation.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rtra_vla.data.schema import ACTION_ORDER, Layout
from rtra_vla.data.sources import inventory
from rtra_vla.data.storage import lines


def make_release(layout: Layout, *, candidate: bool, mismatch: str = "") -> None:
    """Write two frames per clip with optional differences in stored inputs."""
    layout.dataset.mkdir(parents=True)
    meta, clips = [], []
    for name in inventory():
        meta.append(
            {
                "clip_id": name,
                "status": "accepted",
                "action_order": ACTION_ORDER,
                "image_sha256": {"00000": "changed" if mismatch == "image" else "same"},
                "tokenizer": {"budget": 10},
            }
        )
        frames = [
            {
                "frame_id": "00000",
                "speed_mps": 0 if mismatch == "speed" else 1,
                "action": [0.1, 0.5, 0.0, 1.0],
                "decision": "The car could" if candidate else "Reverse gear requested.",
                "decision_ids": [1 if candidate else 2],
            },
            {
                "frame_id": "00001",
                "action": [0.0, 0.0, 1.0, 0.0],
                "decision": "be braking." if candidate else "Brake and keep braking.",
                "decision_ids": [3 if candidate else 4],
            },
        ]
        clips.append({"clip_id": name, "frames": frames})
    lines(layout.dataset / "manifest.jsonl", meta)
    lines(layout.dataset / "accepted.jsonl", clips)


def run_comparison(root: Path) -> subprocess.CompletedProcess[str]:
    """Run the public comparison command with isolated storage."""
    return subprocess.run(
        [sys.executable, "experiments/001-data-pipeline/compare_prompts.py", "a", "b"],
        env={**os.environ, "RTRA_HOME": str(root)},
        capture_output=True,
        check=False,
        text=True,
    )


def test_compare_cues(tmp_path: Path) -> None:
    """Allow label changes, count each match once, and keep clip boundaries."""
    make_release(Layout(tmp_path, "a"), candidate=False)
    make_release(Layout(tmp_path, "b"), candidate=True)
    result = run_comparison(tmp_path)
    result.check_returncode()
    totals = json.loads(result.stdout)["total"]
    old, new = totals["baseline"], totals["candidate"]
    n = len(inventory())
    assert old["frames"] == new["frames"] == 2 * n
    assert old["reverse_on_mentions"] == old["brake_on_mentions"] == n
    assert new["reverse_on_mentions"] == old["lowercase_continuations"] == 0
    assert new["uncertainty_terms"] == new["brake_on_mentions"] == n
    assert new["lowercase_continuations"] == new["adjacent_pairs"] == n


@pytest.mark.parametrize("mismatch", ["image", "speed"])
def test_compare_requires_same_inputs(tmp_path: Path, mismatch: str) -> None:
    """Stop before reporting if inputs differ at either manifest or frame level."""
    make_release(Layout(tmp_path, "a"), candidate=False)
    make_release(Layout(tmp_path, "b"), candidate=True, mismatch=mismatch)
    result = run_comparison(tmp_path)
    assert result.returncode != 0
    assert next(iter(inventory())) in result.stderr
    assert not result.stdout
