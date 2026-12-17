"""Migrate verified forward-only pilot labels to fresh four-channel Mini tasks.

This experiment adapter checks the old release and original observations. It
does not relabel, modify the source run, or accept clips with reverse commands.
"""

import argparse
import json
import subprocess

from rtra_vla.data.annotation import process
from rtra_vla.data.audit import assemble
from rtra_vla.data.schema import ACTION_ORDER, Layout, home
from rtra_vla.data.sources import inventory
from rtra_vla.data.storage import lines, read, save
from rtra_vla.data.tokenization import Student, load_student


def transfer(
    source: Layout, target: Layout, old: dict, meta: dict, student: Student
) -> None:
    """Reuse only a complete journal with identical observations and unchanged actions."""
    name = old["clip_id"]
    task = target.tasks / name
    previous = source.tasks / name
    frames = read(task / "frames.jsonl")
    accepted = []
    for prior, current in zip(old["frames"], frames, strict=True):
        label = {key: prior[key] for key in ("frame_id", "decision", "decision_ids")}
        if (
            len(prior["action"]) != 3
            or prior["frame_id"] != current["frame_id"]
            or prior | {"action": [*prior["action"], 0.0]} != current | label
        ):
            raise ValueError(f"Changed inputs {name} {current['frame_id']}")
        accepted.append(label)
    if read(previous / "labels.jsonl") != accepted:
        raise ValueError(f"Labels disagree with release for {name}")
    progress = json.loads((task / "progress.json").read_text())
    if (task / "source.json").exists():
        if (
            json.loads((task / "source.json").read_text())["run_id"] != source.version
            or read(task / "labels.jsonl") != accepted
        ):
            raise ValueError(f"Different migration already present for {name}")
        return
    if progress["started_utc"] or read(task / "attempts.jsonl"):
        raise ValueError(f"Target not fresh: {task}")
    lines(task / "attempts.jsonl", read(previous / "attempts.jsonl"))
    save(task / "progress.json", json.loads((previous / "progress.json").read_text()))
    process(task, student)
    clip = assemble(target, {"clip_id": name, "frames": frames}, meta, student)
    if read(task / "labels.jsonl") != accepted:
        raise ValueError(f"Journal changed for {name}")
    save(task / "source.json", {"run_id": source.version})
    print(name, len(clip["frames"]), "labels verified")


def main() -> None:
    """Authenticate local release bytes and record clip lineage before annotation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("target")
    args = parser.parse_args()
    source, target = Layout(home(), args.source), Layout(home(), args.target)
    run_path = target.run / "summary/run.json"
    run = json.loads(run_path.read_text())
    if run["status"] != "running" or source == target:
        raise ValueError("Expected a distinct running destination")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=source.dataset, check=True
    )
    old_meta = {r["clip_id"]: r for r in read(source.dataset / "manifest.jsonl")}
    meta = {r["clip_id"]: r for r in read(target.processed / "manifest.jsonl")}
    student = load_student(target.root)
    for old in read(source.dataset / "accepted.jsonl"):
        name = old["clip_id"]
        if (
            name not in inventory()
            or old_meta[name]["action_order"] != list(ACTION_ORDER[:3])
            or old_meta[name]["image_sha256"] != meta[name]["image_sha256"]
        ):
            raise ValueError(f"Incompatible source {name}")
        transfer(source, target, old, meta[name], student)
    run["label_source_run"] = source.version
    command = f"uv run experiments/001-data-pipeline/reuse_labels.py {source.version} {target.version}"
    if command not in run["commands"]:
        run["commands"].insert(3, command)
    save(run_path, run)


if __name__ == "__main__":
    main()
