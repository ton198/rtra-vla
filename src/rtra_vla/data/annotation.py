"""Build full-coverage contact sheets and validate chronological submissions.

The atomic attempt journal is authoritative. Labels, retries and progress are
reconstructed snapshots. Only the assigned teacher supplies decision text.
"""

import fcntl
import json
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageDraw

from .schema import ACTION_ORDER, Label, Layout, Settings
from .storage import lines, read, save
from .tokenization import BUDGET, Student


def now() -> str:
    """Use absolute UTC timestamps for resumable task timing."""
    return datetime.now(UTC).isoformat()


def _overview(folder: Path, frames: list[dict], images: Path, batch: int) -> None:
    """Render all frames chronologically and publish a matching compact control table."""
    folder.mkdir(exist_ok=True)
    for start in range(0, len(frames), batch):
        page = folder / f"{start // batch:03d}"
        canvas = Image.new("RGB", (1280, 720))
        draw = ImageDraw.Draw(canvas)
        table = ["frame_id speed_mps " + " ".join(ACTION_ORDER)]
        for i, frame in enumerate(frames[start : start + batch]):
            x, y = i % 4 * 320, i // 4 * 180
            with Image.open(images / frame["rgb_front"]) as image:
                canvas.paste(image.resize((320, 180), Image.Resampling.LANCZOS), (x, y))
            draw.text(
                (x + 4, y + 2),
                frame["frame_id"],
                fill="white",
                stroke_width=2,
                stroke_fill="black",
                font_size=17,
            )
            table.append(
                " ".join(
                    map(
                        str,
                        [
                            frame["frame_id"],
                            round(frame["speed_mps"], 3),
                            *frame["action"],
                        ],
                    )
                )
            )
        canvas.save(page.with_suffix(".jpg"), quality=93)
        page.with_suffix(".txt").write_text("\n".join(table) + "\n")


def create_tasks(layout: Layout, config: Settings) -> None:
    """Prepare isolated tasks without resetting existing progress on resume."""
    for clip in read(layout.processed / "prepared.jsonl"):
        task = layout.tasks / clip["clip_id"]
        task.mkdir(parents=True, exist_ok=True)
        frames = clip["frames"]
        spec = {"images": str(layout.processed / "images"), **asdict(config)}
        if (task / "task.json").exists():
            if (
                json.loads((task / "task.json").read_text()) != spec
                or read(task / "frames.jsonl") != frames
            ):
                raise ValueError(f"Task changed: {task}")
            continue
        lines(task / "frames.jsonl", frames)
        _overview(
            task / "overview", frames, layout.processed / "images", config.batch_size
        )
        lines(task / "attempts.jsonl", [])
        _snapshot(task, frames, [], config, None)
        save(task / "task.json", spec)


def _response(raw: str, requested: list[str]) -> tuple[dict[str, str], str | None]:
    """Reject ambiguous frame assignments before associating response text to IDs."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as error:
        return {}, str(error)
    if (
        not isinstance(obj, dict)
        or set(obj) != {"labels"}
        or not isinstance(obj["labels"], list)
    ):
        return {}, "expected object with labels array"
    parsed = {}
    for item in obj["labels"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"frame_id", "decision"}
            or not all(isinstance(v, str) for v in item.values())
        ):
            return {}, "expected frame_id and decision strings"
        fid = item["frame_id"]
        if fid in parsed or fid not in requested:
            return {}, f"duplicate, locked or unrequested frame {fid}"
        parsed[fid] = item["decision"]
    return parsed, None


def _state(frames: list[dict], attempts: list[dict], config: Settings) -> dict:
    """Select only unlocked IDs of the earliest unfinished batch."""
    locked = {row["frame_id"]: row for row in attempts if not row["error"]}
    counts = Counter(row["frame_id"] for row in attempts)
    exhausted = [
        fid
        for fid, n in counts.items()
        if n > config.max_rewrites and fid not in locked
    ]
    pending = []
    for start in range(0, len(frames), config.batch_size):
        pending = [
            f["frame_id"]
            for f in frames[start : start + config.batch_size]
            if f["frame_id"] not in locked
        ]
        if pending:
            break
    status = "rejected" if exhausted else "pending" if pending else "complete"
    return {
        "status": status,
        "locked": len(locked),
        "total": len(frames),
        "exhausted": exhausted,
        "page": len(locked) // config.batch_size if pending else None,
        "requested": pending if not exhausted else [],
    }


def _snapshot(
    task: Path,
    frames: list[dict],
    attempts: list[dict],
    config: Settings,
    started: str | None,
) -> dict:
    """Materialize ordered labels and failure context from durable attempts."""
    state = _state(frames, attempts, config)
    accepted = {
        a["frame_id"]: asdict(Label(a["frame_id"], a["decision"], a["ids"]))
        for a in attempts
        if not a["error"]
    }
    lines(
        task / "labels.jsonl",
        (accepted[f["frame_id"]] for f in frames if f["frame_id"] in accepted),
    )
    failures = []
    for row in attempts:
        if not row["error"]:
            continue
        fid = row["frame_id"]
        failures.append(
            {
                **row,
                "target": BUDGET,
                "neighbors": [
                    accepted[k]
                    for k in (f"{int(fid) - 1:05d}", f"{int(fid) + 1:05d}")
                    if k in accepted
                ],
                "resolved": fid in accepted,
            }
        )
    lines(task / "retries.jsonl", failures)
    state.update(
        started_utc=started,
        ended_utc=attempts[-1]["utc"] if state["status"] != "pending" else None,
    )
    save(task / "progress.json", state)
    return {
        **state,
        "feedback": [
            row
            for row in failures
            if not row["resolved"] and row["attempt"] == attempts[-1]["attempt"]
        ],
    }


def process(
    task: Path, student: Student, raw: str | None = None, *, preview: bool = False
) -> dict:
    """Start or resume, optionally measure or commit one response under a per-task lock."""
    with (task / "task.json").open() as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        spec = json.load(file)
        spec.pop("images")
        config = Settings(**spec)
        frames = read(task / "frames.jsonl")
        attempts = read(task / "attempts.jsonl")
        started = (
            json.loads((task / "progress.json").read_text())["started_utc"] or now()
        )
        if raw is None:
            return _snapshot(task, frames, attempts, config, started)
        state = _state(frames, attempts, config)
        requested = state["requested"]
        if not requested:
            raise ValueError(f"Task already {state['status']}")
        answers, problem = _response(raw, requested)
        counts = Counter(a["frame_id"] for a in attempts)
        rows = []
        for fid in requested:
            text = answers.get(fid, "")
            result = student.check(text)
            error = problem or ("missing" if fid not in answers else result.error)
            rows.append(
                {
                    "frame_id": fid,
                    "page": state["page"],
                    "attempt": counts[fid] + 1,
                    "decision": result.text,
                    "ids": result.ids,
                    "length": len(result.ids),
                    "error": error,
                    "utc": now(),
                }
            )
        if preview:
            return {"errors": [r for r in rows if r["error"]]}
        if problem:
            save(
                task / f"invalid-{len(attempts)}.json",
                {"response": raw, "reason": problem},
            )
        attempts.extend(rows)
        lines(task / "attempts.jsonl", attempts)
        return _snapshot(task, frames, attempts, config, started)
