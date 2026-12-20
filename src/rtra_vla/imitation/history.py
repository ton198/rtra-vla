"""Diagnose action-history and language sensitivity on fixed CARLA expert recordings.

All arms generate the same number of current tokens. Each gets the same previous RGBs, speeds
and executed controls. An optional current-image test uses only the full-history
weights and clips. Nothing is trained, selected or driven in this replay.
"""

import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from rtra_vla.data.schema import Layout
from rtra_vla.data.storage import read, save, write_text
from rtra_vla.planner.course import syllabus
from rtra_vla.planner.record import trial

from .episodes import compare, replay_demonstrations
from .evaluation import evaluation_plan
from .experiment import demonstration_source, load_camera
from .front_view import compare_views
from .policy import Camera
from .training import Sample, fingerprint, restore


def history_delta(reference: Path, candidate: Path) -> dict:
    """Count changed decision sequences, rejecting shifted frames or changed first actions."""
    paths = sorted(reference.glob("*.jsonl"))
    if not paths or [p.name for p in paths] != sorted(
        p.name for p in candidate.glob("*.jsonl")
    ):
        raise ValueError("Need exactly the same nonempty set of clips")
    changed = actions = steps = 0
    for path in paths:
        before = read(path)
        after = read(candidate / path.name)
        # Earlier raw-only runs did not record a separate actuator request.
        if (
            not before
            or not after
            or any(
                before[0][field] != after[0][field]
                for field in ("tokens", "student", "history", "frame")
            )
            or before[0]["history"] != 1
        ):
            raise ValueError(f"First frame mismatch at {path}")
        for old, new in zip(before, after, strict=True):
            if (old["frame"], old["history"]) != (new["frame"], new["history"]):
                raise ValueError(f"Different history at {path}")
            if old["history"] > 1:
                steps += 1
                changed += old["tokens"] != new["tokens"]
                actions += old["student"] != new["student"]
    return {
        "changed": changed,
        "changed_actions": actions,
        "with_history": steps,
        "first_frames": len(paths),
    }


def _report(run_id: str, metrics: dict) -> str:
    """Label the paired intervention as sensitivity of a fixed policy on expert states."""
    rows = [
        f"# {run_id}",
        "",
        "Identical expert observations and prior action receipts. No closed-loop driving.",
        "Each change is applied alone. The decoder is held fixed in all arms.",
        "",
        "| Replay | Normalized MAE | Repeated text | Changed text versus full history |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, result in metrics["arms"].items():
        score = result["actions"]
        rows.append(
            f"| {name} | {score['normalized_mae']:.5f} | {score['repeated']}/{score['with_history']} "
            f"| {result['delta']['changed']}/{result['delta']['with_history']} |"
        )
    if "views" in metrics:
        v = metrics["views"]
        rows.extend(
            [
                "",
                f"Current RGB swaps on fixed histories, {v['far']} minus {v['near']}.",
                "Each pair is evaluated both ways. Effort denotes throttle minus brake.",
                "Teacher and full contrasts use natural trajectories. RGB alone keeps all other inputs fixed.",
                "",
                "| Pairs | Count | Teacher | Full | RGB alone | Changed texts |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for group in ("all", "brake_contrast"):
            d = v[group]
            if d["pairs"]:
                rows.append(
                    f"| {group} | {d['pairs']} | {d['teacher_difference']:.5f} | "
                    f"{d['student_difference']:.5f} | {d['image_difference']:.5f} | "
                    f"{d['changed_text']}/{2 * d['pairs']} |"
                )
    return "\n".join(rows) + "\n"


def evaluate_history(
    root: Path,
    config: Path,
    source_id: str,
    run_id: str,
    smoke: bool,
    views: tuple[str, str] | None = None,
) -> None:
    """Reproduce the locked model and test current images, past text and encoder separately."""
    topic = config.resolve().parent.name
    parent = root / "runs" / topic
    source = parent / Layout(root, source_id).version
    plan, origin = evaluation_plan(config, source, smoke)
    demos = parent / Layout(root, origin["demonstrations"]["id"]).version
    if demonstration_source(demos, plan) != origin["demonstrations"]:
        raise ValueError("Changed source demonstrations")
    exercises = syllabus(plan.pilot.course, plan.schedule.advanced)
    if views is not None:
        lengths = {e.case.name: e.case.ticks for e in exercises if e.case.name in views}
        if len(lengths) != 2 or len(set(lengths.values())) != 1:
            raise ValueError("Need two different recorded tasks with equal horizons")
    cfg = {
        "source": origin,
        "views": views,
        "simulation": plan.simulation(),
        "camera": plan.camera(),
        "conditions": ["full", "no_past_text", "initial_encoder"],
    }
    with trial(root, topic, run_id, cfg, plan.schedule.seed) as directory:
        camera = load_camera(root, plan)
        camera.model.requires_grad_(False)
        save(
            directory / "summary/environment.json",
            {
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(),
                "gpu_selection": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "replay_only": True,
            },
        )
        summary = directory / "summary"
        output = directory / "artifacts"
        metrics = {"arms": {}, "excluded": 0}

        def measure(name: str, policy: Camera) -> list[Sample]:
            """Replay the original held-out trajectories and return their observed inputs."""
            path = output / name
            samples = replay_demonstrations(
                policy, demos, "held_out", plan.pilot.validation_scenes, exercises, path
            )
            metrics["arms"][name] = {
                "parameters": fingerprint(policy.model),
                "actions": compare(samples),
                "delta": history_delta(output / "full", path),
            }
            save(summary / "metrics.json", metrics)
            return samples

        checkpoints = source / "checkpoints"
        restore(checkpoints / "student.pt", origin["sha256"], camera, plan.sft.prompt)
        selected = fingerprint(camera.model)
        full = measure("full", camera)
        previous = source / "artifacts" / f"teacher-test-{origin['selected']}"
        expected = json.loads((source / "summary/metrics.json").read_text())
        matched = expected["stages"][origin["selected"]]["matched"]
        repeat = history_delta(previous, output / "full")
        if (
            repeat["changed"]
            or repeat["changed_actions"]
            or matched != metrics["arms"]["full"]["actions"]
        ):
            raise RuntimeError("Fixed replay differs from original matched evaluation")
        if views is not None:
            metrics["views"] = compare_views(
                camera,
                full,
                plan.pilot.validation_scenes,
                *views,
                output / "views.jsonl",
            )
            if fingerprint(camera.model) != selected:
                raise RuntimeError("Image intervention changed parameters")
            save(summary / "metrics.json", metrics)
        del full
        measure("no_past_text", replace(camera, history_text=False))
        if fingerprint(camera.model) != selected:
            raise RuntimeError("Text intervention changed parameters")
        reference = plan.pre_joint_stage
        head = deepcopy(camera.model.head.state_dict())
        restore(
            checkpoints / f"{reference}.pt",
            origin[f"{reference}_sha256"],
            camera,
            plan.sft.prompt,
        )
        camera.model.head.load_state_dict(head)
        initial = expected["stages"][reference]["fit"]["initial_parameters"]
        if fingerprint(camera.model) != {
            "encoder": initial["encoder"],
            "decoder": selected["decoder"],
        }:
            raise RuntimeError("Expected the initial encoder and locked decoder")
        measure("initial_encoder", camera)
        write_text(summary / "report.md", _report(run_id, metrics))
