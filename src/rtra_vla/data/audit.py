"""Independent stored-frame validation and review samples. Never rewrite teacher labels."""

import json
import math
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw

from .actions import decode
from .schema import Layout
from .sources import sha256
from .storage import read
from .tokenization import Student


def validate_clip(clip: dict, meta: dict, images: Path, student: Student) -> None:
    """Re-encode decisions, re-decode controls and verify original JPEGs for every frame."""
    name = meta["clip_id"]
    frames = clip["frames"]
    if clip["clip_id"] != name or not frames or len(frames) != meta["frames"]:
        raise ValueError(f"{name} clip identity or length mismatch")
    for n, frame in enumerate(frames):
        fid = f"{n:05d}"
        where = f"{name} {fid}"
        expected = f"{name}/camera/rgb_front/{fid}.jpg"
        if frame["frame_id"] != fid or frame["rgb_front"] != expected:
            raise ValueError(f"{where} frame order or image path")
        if sha256(images / expected) != meta["image_sha256"][fid]:
            raise ValueError(f"{where} image hash")
        with Image.open(images / expected) as image:
            image.load()
        if (
            not math.isfinite(frame["speed_mps"])
            or type(frame["expert_action_index"]) is not int
            or list(decode(frame["expert_action_index"])) != frame["action"]
        ):
            raise ValueError(f"{where} invalid observation or control")
        result = student.check(frame["decision"])
        if (
            result.error
            or result.text != frame["decision"]
            or result.ids != frame["decision_ids"]
            or any(type(k) is not int for k in frame["decision_ids"])
        ):
            raise ValueError(f"{where} decision mismatch")


def assemble(layout: Layout, prepared: dict, meta: dict, student: Student) -> dict:
    """Join immutable successes by key and verify task provenance against preparation."""
    name = prepared["clip_id"]
    task = layout.tasks / name
    progress = json.loads((task / "progress.json").read_text())
    if (
        progress["status"] != "complete"
        or read(task / "frames.jsonl") != prepared["frames"]
    ):
        raise ValueError(f"{name} unfinished or modified task")
    labels = read(task / "labels.jsonl")
    successes = [
        {"frame_id": r["frame_id"], "decision": r["decision"], "decision_ids": r["ids"]}
        for r in read(task / "attempts.jsonl")
        if not r["error"]
    ]
    if labels != sorted(successes, key=lambda row: row["frame_id"]):
        raise ValueError(f"{name} labels disagree with journal")
    frames = []
    for obs, label in zip(prepared["frames"], labels, strict=True):
        if obs["frame_id"] != label["frame_id"]:
            raise ValueError(f"{name} mismatched label {label['frame_id']}")
        frames.append(obs | label)
    clip = {"clip_id": name, "frames": frames}
    validate_clip(clip, meta, layout.processed / "images", student)
    return clip


def sample_rows(frames: list[dict], retries: list[dict]) -> dict[str, list[dict]]:
    """Select consecutive frames around a change, stable motion and first rewrite if present."""
    changes = [
        i for i, (a, b) in enumerate(pairwise(frames), 1) if a["action"] != b["action"]
    ]
    change = next(
        (i for i in changes if frames[i]["action"][2]), next(iter(changes), 0)
    )
    stable = next(
        (
            i
            for i in range(1, len(frames) - 1)
            if frames[i]["speed_mps"] > 3
            and frames[i - 1]["action"]
            == frames[i]["action"]
            == frames[i + 1]["action"]
        ),
        len(frames) // 2,
    )
    centers = {"ordinary": stable, "change": change}
    reverse = next((i for i, f in enumerate(frames) if f["action"][3]), None)
    if reverse is not None:
        centers["reverse"] = reverse
    if retries:
        centers["rewrite"] = int(retries[0]["frame_id"])
    return {key: frames[max(0, i - 1) : i + 2] for key, i in centers.items()}


def review(layout: Layout, clip: dict) -> Path:
    """Build a compact evidence sheet with frame, speed, action and exact decision text."""
    name = clip["clip_id"]
    rows = sample_rows(clip["frames"], read(layout.tasks / name / "retries.jsonl"))
    canvas = Image.new("RGB", (1080, 256 * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, (key, frames) in enumerate(rows.items()):
        for i, frame in enumerate(frames):
            x, y = i * 360, j * 256
            with Image.open(layout.processed / "images" / frame["rgb_front"]) as image:
                canvas.paste(image.resize((360, 202), Image.Resampling.LANCZOS), (x, y))
            values = ", ".join(f"{value:g}" for value in frame["action"])
            caption = (
                f"{key} {frame['frame_id']} {frame['speed_mps']:.2f} m/s [{values}]"
            )
            draw.text((x + 3, y + 203), caption, fill="black", font_size=14)
            text = frame["decision"]
            mid = text.rfind(" ", 0, 53) if len(text) > 53 else len(text)
            draw.multiline_text(
                (x + 3, y + 219),
                text[:mid] + "\n" + text[mid:].strip(),
                fill="black",
                font_size=13,
            )
    path = layout.run / "summary" / "samples" / f"{name}.jpg"
    path.parent.mkdir(exist_ok=True)
    canvas.save(path, quality=95)
    return path
