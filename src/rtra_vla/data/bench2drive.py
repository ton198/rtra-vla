"""Stream Mini archives and align verified observations to same-frame TCP actions.

Only paired original JPEGs are published. No teacher text enters preparation.
"""

import gzip
import io
import json
import math
import re
import tarfile
import zipfile
import zlib
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from .actions import TCP_COMMIT, ReverseAction, decode
from .schema import Clip, Frame, Layout, Settings
from .sources import BASE, RAW, REVISION, inventory, sha256, verify
from .storage import lines

_STREAMS = {"camera/rgb_front": ".jpg", "anno": ".json.gz", "expert_assessment": ".npz"}
_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    OSError,
    EOFError,
    OverflowError,
    IndexError,
    tarfile.TarError,
    zipfile.BadZipFile,
    zlib.error,
)


def _streams(path: Path, clip: str) -> dict[str, dict[int, bytes]]:
    """Index only the required streams, never extracting arbitrary archive paths."""
    streams = {name: {} for name in _STREAMS}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            parent, _, filename = member.name.removeprefix("./").rpartition("/")
            name = parent.removeprefix(clip + "/")
            if name not in streams or not filename.endswith(_STREAMS[name]):
                continue
            stem = filename.removesuffix(_STREAMS[name])
            if not re.fullmatch(r"-?[0-9]+", stem) or parent != f"{clip}/{name}":
                raise ValueError(f"Invalid member {member.name}")
            number = int(stem)
            if number in streams[name]:
                raise ValueError(f"Duplicate frame {member.name}")
            if stem != f"{number:05d}":
                raise ValueError(f"Unexpected frame format {member.name}")
            with archive.extractfile(member) as source:
                streams[name][number] = source.read()
    return streams


def _align(streams: dict[str, dict[int, bytes]]) -> tuple[list[int], list[dict]]:
    """Allow just the known leading expert record and a single trailing observation."""
    images, annotations, expert = (set(streams[name]) for name in _STREAMS)
    if images != annotations:
        raise ValueError(f"image/anno mismatch {sorted(images ^ annotations)}")
    if not images or min(images) != 0:
        raise ValueError("Missing frame 00000")
    missing = set(range(max(images) + 1)) - images
    if missing:
        raise ValueError(f"Missing observations {sorted(missing)}")
    excluded = []
    if -1 in expert:
        expert.remove(-1)
        excluded.append({"frame_id": "-0001", "reason": "expert without observation"})
    if max(images) not in expert:
        images.remove(max(images))
        excluded.append(
            {"frame_id": f"{len(images):05d}", "reason": "observation without expert"}
        )
    if not images or expert != images:
        raise ValueError(f"Expert pairing failure {sorted(expert ^ images)}")
    return sorted(images), excluded


def _inputs(number: int, streams: dict[str, dict[int, bytes]]) -> tuple[dict, float]:
    """Validate JPEG, top-level speed and scalar expert index before integer conversion."""
    with Image.open(
        io.BytesIO(streams["camera/rgb_front"][number]), formats=["JPEG"]
    ) as image:
        image.load()
    anno = json.loads(gzip.decompress(streams["anno"][number]))
    speed = anno["speed"]
    if (
        type(speed) not in (int, float)
        or not math.isfinite(speed)
        or abs(speed) > np.finfo(np.float32).max
    ):
        raise ValueError(f"Invalid speed {speed!r}")
    with np.load(
        io.BytesIO(streams["expert_assessment"][number]), allow_pickle=False
    ) as arr:
        values = arr["arr_0"]
        if values.ndim != 1:
            raise ValueError(f"Invalid expert array {values.shape}")
        index = values[-1].item()
    return anno, index


def _parse(
    number: int, streams: dict[str, dict[int, bytes]], clip: str
) -> tuple[Frame, list]:
    """Build supervision only when the action fits the three-control interface."""
    anno, index = _inputs(number, streams)
    speed = anno["speed"]
    action = decode(index)
    fid = f"{number:05d}"
    frame = Frame(
        fid, f"{clip}/camera/rgb_front/{fid}.jpg", float(speed), int(index), action
    )
    return frame, [anno.get(key) for key in ("steer", "throttle", "brake")]


def prepare_clip(path: Path, images: Path, clip: str) -> tuple[Clip, dict]:
    """Isolate a whole clip on alignment or frame failure and report same-frame differences."""
    streams = _streams(path, clip)
    numbers, excluded = _align(streams)
    frames = []
    differences = []
    hashes = {}
    for number in numbers:
        try:
            frame, controls = _parse(number, streams, clip)
        except _ERRORS as error:
            raise ValueError(f"{number:05d} {type(error).__name__}: {error}") from error
        frames.append(frame)
        if any(
            not isinstance(a, (float, int)) or not math.isclose(a, b, abs_tol=1e-6)
            for a, b in zip(controls, frame.action, strict=True)
        ):
            differences.append(
                {
                    "frame_id": frame.frame_id,
                    "anno": [
                        v
                        if isinstance(v, (float, int)) and math.isfinite(v)
                        else repr(v)
                        for v in controls
                    ],
                    "expert": frame.action,
                }
            )
    for frame in frames:
        target = images / frame.rgb_front
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("xb") as stream:
            stream.write(streams["camera/rgb_front"][int(frame.frame_id)])
        hashes[frame.frame_id] = sha256(target)
    return Clip(clip, frames), {
        "excluded": excluded,
        "control_differences": differences,
        "image_sha256": hashes,
    }


def prepare(layout: Layout, config: Settings) -> list[dict]:
    """Verify the full inventory and retain independent failure records per clip."""
    output = layout.processed
    output.mkdir(parents=True)
    manifest, prepared, failures = [], [], []
    for clip, entry in inventory().items():
        path = layout.root / RAW / f"{clip}.tar.gz"
        row = {
            "clip_id": clip,
            "source": f"{BASE}/{path.name}",
            **entry,
            "revision": REVISION,
            "tcp_commit": TCP_COMMIT,
            "action_order": ["steer", "throttle", "brake"],
            "action_source": "expert_assessment[t].arr_0[-1]",
            "sample_hz": config.sample_hz,
        }
        try:
            verify(path, entry["sha256"], entry["size"])
            result, details = prepare_clip(path, output / "images", clip)
        except _ERRORS as error:
            row.update(
                status="rejected",
                failure_kind=type(error.__cause__ or error).__name__,
                reason=f"{type(error).__name__}: {error}",
            )
            failures.append(row)
        else:
            frames = result.frames
            speeds = [frame.speed_mps for frame in frames]
            row.update(
                **details,
                status="prepared",
                frames=len(frames),
                frame_range=[frames[0].frame_id, frames[-1].frame_id],
                duration_s=len(frames) / config.sample_hz,
                speed_range_mps=[min(speeds), max(speeds)],
                action_indices=Counter(frame.expert_action_index for frame in frames),
            )
            prepared.append(asdict(result))
        manifest.append(row)
    lines(output / "prepared.jsonl", prepared)
    lines(output / "rejected.jsonl", failures)
    lines(output / "manifest.jsonl", manifest)
    return manifest


def inspect_rejection(path: Path, clip: str, sample_hz: int) -> dict:
    """Rescan an isolated archive for all offending frames without publishing partial clips."""
    streams = _streams(path, clip)
    numbers, excluded = _align(streams)
    speeds = []
    indices = Counter()
    problems = []
    for n in numbers:
        fid = f"{n:05d}"
        try:
            anno, index = _inputs(n, streams)
            speeds.append(anno["speed"])
            decode(index)
        except ReverseAction as error:
            problems.append(
                {
                    "frame_id": fid,
                    "reason": str(error),
                    "expert_action_index": int(index),
                    "speed_mps": anno["speed"],
                    "anno_reverse": anno.get("reverse"),
                }
            )
        except _ERRORS as error:
            problems.append(
                {"frame_id": fid, "reason": f"{type(error).__name__}: {error}"}
            )
            continue
        indices[int(index)] += 1
    return {
        "paired_frames": len(numbers),
        "excluded": excluded,
        "paired_duration_s": len(numbers) / sample_hz,
        "speed_range_mps": [min(speeds), max(speeds)] if speeds else None,
        "action_indices": indices,
        "invalid_frames": problems,
    }
