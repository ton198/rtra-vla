"""Transcode saved CARLA RGB observations for the offline dashboard.

Run where the original NumPy recordings live. The viewer joins these frames to
the original JSON logs separately, without changing the archived runs.
"""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


def pack_clip(output: zipfile.ZipFile, path: Path) -> int:
    """Store each RGB observation by its recorded simulator frame ID."""
    rows = path.with_suffix(".jsonl").read_text().splitlines()
    rgb = np.load(path, mmap_mode="r", allow_pickle=False)
    if rgb.shape != (len(rows), 288, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected camera recording shape or type at {path}")
    for row, frame in zip(rows, rgb, strict=True):
        frame_id = json.loads(row)["frame"]
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, "WEBP", quality=92, method=4)
        output.writestr(
            f"{path.parent.name}/{path.stem}/{frame_id}.webp", buf.getvalue()
        )
    return len(rows)


def pack(run: Path, destination: Path) -> None:
    """Collect all four test stages and the expert recordings once."""
    config = json.loads((run / "summary/config.json").read_text())
    demo = run.parent / config["demonstrations"]["id"]
    tests = sorted((run / "artifacts").glob("test-*/*.npy"))
    expert = sorted((demo / "artifacts/held_out").glob("*.npy"))
    if len(tests) != 48 or len(expert) != 12:
        raise ValueError("Expected 48 student and 12 expert clips")
    with zipfile.ZipFile(destination, "x") as output:
        count = sum(pack_clip(output, path) for path in tests + expert)
    print(count, "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.run, args.destination)
