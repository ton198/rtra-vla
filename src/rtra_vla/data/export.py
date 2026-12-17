"""Publish self-contained driving clips, per-run metrics and a checked training interface."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .actions import TCP_COMMIT, decode
from .annotation import now
from .audit import assemble, review, validate_clip
from .quality import metrics, report
from .schema import ACTION_ORDER, Layout
from .sources import REVISION, inventory
from .storage import checksums, lines, read, save, write_text
from .tokenization import BUDGET, MODEL, SHA256, Student
from .tokenization import REVISION as TOKENIZER_REVISION


def training_arrays(clip: dict) -> dict[str, np.ndarray]:
    """Return CPU [T] paths, speeds and indices, [T,10] IDs and [T,4] raw controls."""
    frames = clip["frames"]
    result = {
        key: np.asarray([frame[key] for frame in frames], dtype=dtype)
        for key, dtype in (
            ("rgb_front", str),
            ("speed_mps", np.float32),
            ("decision_ids", np.int64),
            ("expert_action_index", np.int64),
            ("action", np.float32),
        )
    }
    for key, values in result.items():
        dims = {"decision_ids": (BUDGET,), "action": (len(ACTION_ORDER),)}.get(key, ())
        if values.shape != (len(frames), *dims) or (
            key != "rgb_front" and not np.isfinite(values).all()
        ):
            raise ValueError(f"{clip['clip_id']}: invalid {key}")
    for frame in frames:
        if tuple(frame["action"]) != decode(frame["expert_action_index"]):
            raise ValueError(
                f"{clip['clip_id']} {frame['frame_id']}: action disagrees with TCP index"
            )
    return result


def _inputs(layout: Layout) -> tuple[list[dict], dict[str, dict]]:
    """Check every inventory entry and the exact set of prepared clips."""
    manifest = read(layout.processed / "manifest.jsonl")
    prepared = read(layout.processed / "prepared.jsonl")
    # Existing Mini runs predate the batch field.
    batch = json.loads((layout.run / "summary/run.json").read_text()).get("base_batch")
    source = inventory(batch)
    if [row["clip_id"] for row in manifest] != list(source):
        raise ValueError("Incomplete or duplicate clip inventory")
    for row in manifest:
        name = row["clip_id"]
        if (
            row["status"] not in ("prepared", "rejected")
            or row.get("base_batch") != batch
            or row["action_order"] != list(ACTION_ORDER)
            or row["revision"] != REVISION
            or row["tcp_commit"] != TCP_COMMIT
            or row["sha256"] != source[name]["sha256"]
            or row["size"] != source[name]["size"]
        ):
            raise ValueError(f"{name} unexpected provenance")
    if [row["clip_id"] for row in prepared] != [
        m["clip_id"] for m in manifest if m["status"] == "prepared"
    ]:
        raise ValueError("Prepared set does not match manifest")
    return manifest, {row["clip_id"]: row for row in prepared}


def audit_task(layout: Layout, name: str, student: Student) -> Path:
    """Check an individual clip before others finish, including the pilot gate."""
    manifest, prepared = _inputs(layout)
    if name not in prepared:
        raise ValueError(f"Unknown or quarantined clip {name}")
    meta = next(row for row in manifest if row["clip_id"] == name)
    clip = assemble(layout, prepared[name], meta, student)
    training_arrays(clip)
    summary = layout.run / "summary"
    if (summary / "SHA256SUMS").exists():
        return summary / "samples" / f"{name}.jpg"
    return review(layout, clip)


def _deliver(
    folder: Path,
    layout: Layout,
    clips: list[dict],
    manifest: list[dict],
    student: Student,
) -> None:
    """Copy original JPEGs, reload JSONL, verify each clip and generate complete checksums."""
    lines(folder / "manifest.jsonl", manifest)
    lines(folder / "accepted.jsonl", clips)
    lines(folder / "rejected.jsonl", (m for m in manifest if m["status"] == "rejected"))
    accepted = [m for m in manifest if m["status"] == "accepted"]
    for clip, meta in zip(read(folder / "accepted.jsonl"), accepted, strict=True):
        for frame in clip["frames"]:
            relative = frame["rgb_front"]
            target = folder / relative
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(layout.processed / "images" / relative, target)
        validate_clip(clip, meta, folder, student)
        training_arrays(clip)
    checksums(folder)


def _collect(layout: Layout, student: Student) -> tuple[list[dict], list[dict], dict]:
    """Require terminal tasks, preserve failures and summarize accepted clips only."""
    manifest, prepared = _inputs(layout)
    clips, times, per_clip = [], [], {}
    for meta in manifest:
        name = meta["clip_id"]
        meta["tokenizer"] = {
            "model": MODEL,
            "revision": TOKENIZER_REVISION,
            "sha256": SHA256,
            "budget": BUDGET,
        }
        if meta["status"] == "rejected":
            continue
        task = layout.tasks / name
        state = json.loads((task / "progress.json").read_text())
        if state["status"] == "rejected":
            meta.update(
                status="rejected",
                reason=f"Retries exhausted {state['exhausted']}",
                invalid_frames=read(task / "retries.jsonl"),
            )
            continue
        clip = assemble(layout, prepared[name], meta, student)
        review(layout, clip)
        state["rewritten_frames"] = len(
            {r["frame_id"] for r in read(task / "retries.jsonl")}
        )
        origin = task / "source.json"
        label_source = (
            json.loads(origin.read_text())["run_id"]
            if origin.exists()
            else layout.version
        )
        state["label_source_run"] = label_source
        usage_path = (
            Layout(layout.root, label_source).run / "artifacts/usage" / f"{name}.json"
        )
        state["codex_usage"] = (
            json.loads(usage_path.read_text()) if usage_path.exists() else None
        )
        times.append(state)
        clips.append(clip)
        meta.update(status="accepted", annotation=state)
        per_clip[name] = metrics([clip], [state]) | {
            "label_source_run": label_source,
            "reused": label_source != layout.version,
            "control_differences": len(meta["control_differences"]),
            "excluded": meta["excluded"],
        }
    total = metrics(clips, times)
    fresh = [
        (clip, t)
        for clip, t in zip(clips, times, strict=True)
        if t["label_source_run"] == layout.version
    ]
    current = metrics([clip for clip, _ in fresh], [t for _, t in fresh])
    total["reused_frames"] = total["frames"] - current["frames"]
    total["excluded_boundary_records"] = sum(
        len(m.get("excluded", [])) for m in manifest
    )
    total["quarantined_clips"] = len(manifest) - len(clips)
    total["quarantined_paired_frames"] = sum(
        m.get("paired_frames", m.get("frames", 0))
        for m in manifest
        if m["status"] == "rejected"
    )
    total["control_differences"] = sum(
        m["control_differences"] for m in per_clip.values()
    )
    rejected = [m for m in manifest if m["status"] == "rejected"]
    return (
        clips,
        manifest,
        {
            "total": total,
            "current_run": current,
            "clips": per_clip,
            "rejected": rejected,
        },
    )


def export(layout: Layout, student: Student) -> dict:
    """Publish a fresh version only after validation. Record partial coverage explicitly."""
    summary = layout.run / "summary"
    run = json.loads((summary / "run.json").read_text())
    if (
        layout.dataset.exists()
        or run["status"] != "running"
        or run["run_id"] != layout.version
    ):
        raise ValueError("Run is already archived or version conflicts")
    clips, manifest, stats = _collect(layout, student)
    layout.dataset.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=layout.dataset.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        _deliver(staging, layout, clips, manifest, student)
        staging.rename(layout.dataset)
    save(summary / "metrics.json", stats)
    write_text(
        summary / "report.md", report(summary, stats, base_batch=run.get("base_batch"))
    )
    status = "partial" if stats["rejected"] else "success"
    run.update(
        status=status if clips else "failed",
        ended_utc=now(),
        export_git_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        accepted=len(clips),
        rejected=len(stats["rejected"]),
    )
    save(summary / "run.json", run)
    checksums(summary)
    return stats["total"]
