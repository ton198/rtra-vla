"""Run paired original-prompt and driving-skill experiments on a frozen Qwen3-VL.

Select action weights on training roads before opening any held-out recordings.
Keep every stage for planned comparisons of autonomous behavior and matched states.
"""

import json
import logging
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import transformers

from rtra_vla.data.schema import Layout
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import save, write_text
from rtra_vla.data.tokenization import REVISION
from rtra_vla.planner.controls import TESLA, Controller
from rtra_vla.planner.course import ranking, syllabus
from rtra_vla.planner.record import trial
from rtra_vla.sft.experiment import load_model
from rtra_vla.sim.carla_world import CarlaWorld

from .config import Plan
from .episodes import Circuit, collect, compare, replay_demonstrations
from .policy import Camera
from .training import fit, restore

logger = logging.getLogger(__name__)


def _source(path: Path, plan: Plan) -> dict:
    """Require a completed teacher run with exactly matching CARLA settings and splits."""
    summary = path / "summary"
    info = json.loads((summary / "run.json").read_text())
    config = json.loads((summary / "config.json").read_text())
    if (
        info["run_id"] != path.name
        or info["status"] != "success"
        or config["variant"] != "demonstrate"
        or config["simulation"] != plan.simulation()
    ):
        raise ValueError(f"Wrong demonstration source at {path}")
    return {
        "id": path.name,
        "git_sha": info["git_sha"],
        "manifest_sha256": sha256(summary / "metrics.json"),
    }


def _autonomous(
    room: Circuit, camera: Camera, scenes: list[int], output: Path, seed: int
) -> dict:
    """Keep expert labels for comparison, never feeding them to the acting policy."""
    results, samples = collect(
        room, camera, scenes, output, probability=0.0, rng=np.random.default_rng(seed)
    )
    if any(
        row["teacher_ticks"] for group in results.values() for row in group["records"]
    ):
        raise RuntimeError("Teacher intervention in autonomous evaluation")
    return {"results": results, "actions": compare(samples)}


def _train(
    plan: Plan, room: Circuit, camera: Camera, demos: Path, directory: Path
) -> dict:
    """Warm up, train through action history, then aggregate labels from visited states."""
    cfg = plan.schedule
    scenes = plan.pilot.train_scenes
    outputs = directory / "artifacts"
    checkpoints = directory / "checkpoints"
    data = replay_demonstrations(
        camera, demos, "train", scenes, room.exercises, outputs / "teacher-train"
    )
    stages = {}
    rng = np.random.default_rng(cfg.seed)
    schedule = [("decoder", cfg.warmup, None), ("joint", cfg.joint, None)]
    schedule.extend(
        (f"online-{i}", cfg.aggregate, p)
        for i, p in enumerate(cfg.teacher_probability, 1)
    )
    metrics = {"initial": compare(data), "stages": stages, "excluded": 0}
    for index, (name, budget, probability) in enumerate(schedule):
        stage = {"teacher_probability": probability}
        if probability is not None:
            results, samples = collect(
                room,
                camera,
                scenes,
                outputs / f"rollout-{name}",
                probability=probability,
                rng=np.random.default_rng([cfg.seed, index]),
            )
            stage["collection"] = {"results": results, "actions": compare(samples)}
            data.extend(samples)
        stage["fit"] = fit(
            camera,
            data,
            budget,
            rng,
            plan.sft.clip_norm,
            checkpoints / f"{name}.pt",
            plan.sft.prompt,
        )
        stage["selection"] = _autonomous(
            room,
            camera,
            scenes[: cfg.selection_roads],
            outputs / f"select-{name}",
            cfg.seed,
        )
        stage["rank"] = ranking(stage["selection"]["results"])
        stages[name] = stage
        logger.info("Training-road rank %s %s", name, stage["rank"])
        save(directory / "summary" / "metrics.json", metrics)
    best = max(stages, key=lambda name: stages[name]["rank"])
    selected = checkpoints / "student.pt"
    shutil.copyfile(checkpoints / f"{best}.pt", selected)
    metrics.update(selected=best, sha256=sha256(selected))
    logger.info("Locked %s before all held-out comparisons", best)
    save(directory / "summary" / "metrics.json", metrics)
    return metrics


def _evaluate(
    plan: Plan,
    room: Circuit,
    camera: Camera,
    demos: Path,
    directory: Path,
    metrics: dict,
) -> None:
    """Run the same held-out comparisons on every checkpoint after locking selection."""
    outputs = directory / "artifacts"
    scenes = plan.pilot.validation_scenes
    for name, stage in metrics["stages"].items():
        path = directory / "checkpoints" / f"{name}.pt"
        restore(path, stage["fit"]["sha256"], camera, plan.sft.prompt)
        stage["matched"] = compare(
            replay_demonstrations(
                camera,
                demos,
                "held_out",
                scenes,
                room.exercises,
                outputs / f"teacher-test-{name}",
            )
        )
        stage["evaluation"] = _autonomous(
            room, camera, scenes, outputs / f"test-{name}", plan.schedule.seed
        )
        results = stage["evaluation"]["results"]
        logger.info(
            "Held out %s matched=%.5f autonomous=%s",
            name,
            stage["matched"]["normalized_mae"],
            {key: value["successes"] for key, value in results.items()},
        )
        save(directory / "summary" / "metrics.json", metrics)
    restore(
        directory / "checkpoints" / "student.pt",
        metrics["sha256"],
        camera,
        plan.sft.prompt,
    )


def _report(run_id: str, variant: str, metrics: dict, smoke: bool) -> str:
    """Distinguish autonomous passes from errors measured on identical expert frames."""
    lines = [
        f"# {run_id}",
        "",
        "Shortened integration check only."
        if smoke
        else "CARLA synchronous camera course.",
        "",
    ]
    if variant == "demonstrate":
        for key in ("train", "held_out"):
            results = metrics[key]["results"]
            lines.append(
                f"Expert {key} passed {results['successes']}/{results['episodes']}."
            )
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            f"Frozen native Qwen, {variant} prompt. Selected {metrics['selected']} on training roads.",
            "Matched MAE is clip-mean normalized action error on recorded teacher trajectories.",
            "Autonomous resets have no teacher interventions. Roads repeat across tasks and stages.",
            "",
            "| Stage | Matched MAE | Autonomous passes | Collisions | Departures |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, stage in metrics["stages"].items():
        results = stage["evaluation"]["results"]
        stats = [
            sum(r[k] for r in results.values())
            for k in ("successes", "episodes", "collisions", "departures")
        ]
        lines.append(
            f"| {name} | {stage['matched']['normalized_mae']:.5f} | {stats[0]}/{stats[1]} | {stats[2]} | {stats[3]} |"
        )
    lines.extend(
        [
            "",
            "These short simulations provide no evidence of real-time or public-road readiness.",
            "",
        ]
    )
    return "\n".join(lines)


def run(
    root: Path,
    config: Path,
    run_id: str,
    port: int,
    variant: str,
    demos: str | None,
    smoke: bool,
) -> None:
    """Claim a new run, verify assets and conduct one camera course on a dedicated port."""
    if not 1024 <= port <= 65533 or (variant == "demonstrate") != (demos is None):
        raise ValueError(
            "Need a dedicated port and a demonstration ID only for students"
        )
    plan = Plan.load(config, variant, smoke)
    cfg = plan.schedule
    pilot = plan.pilot
    topic = config.resolve().parent.name
    teacher = root / cfg.teacher
    if sha256(teacher) != cfg.teacher_sha256:
        raise ValueError("Expert checksum mismatch")
    settings = {
        "variant": variant,
        "simulation": plan.simulation(),
        "port": port,
        "schedule": asdict(cfg),
    }
    if demos is not None:
        source = root / "runs" / topic / Layout(root, demos).version
        settings.update(camera=plan.camera(), demonstrations=_source(source, plan))
    with trial(root, topic, run_id, settings, cfg.seed) as directory:
        size = (plan.sft.width, plan.sft.height)
        with CarlaWorld(port, pilot.dt, size, pilot.timeout) as world:
            train = world.straight_roads(pilot.train_scenes)
            held = world.straight_roads(pilot.validation_scenes)
            if world.map_name.split("/")[-1] != pilot.map_name or len(
                set(train + held)
            ) != len(train + held):
                raise ValueError("Expected disjoint roads in the configured town")
            environment = {
                "carla": world.version,
                "map": world.map_name,
                "train": train,
                "held_out": held,
                "cuda": torch.version.cuda,
                "gpu_selection": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "gpu": torch.cuda.get_device_name(),
                "transformers": transformers.__version__,
            }
            room = Circuit(
                world,
                Controller(teacher, TESLA),
                pilot.course,
                syllabus(pilot.course, cfg.advanced),
            )
            if demos is None:
                save(directory / "summary" / "environment.json", environment)
                metrics = {"excluded": 0}
                for split, scenes in (
                    ("train", pilot.train_scenes),
                    ("held_out", pilot.validation_scenes),
                ):
                    metrics[split] = room.demonstrate(
                        scenes, directory / "artifacts" / split
                    )
                    save(directory / "summary" / "metrics.json", metrics)
            else:
                torch.manual_seed(cfg.seed)
                model, collate = load_model(root / "models" / REVISION, plan.sft)
                model.project.requires_grad_(False)
                model.action_type.requires_grad_(False)
                camera = Camera(model, collate, plan.sft.frames)
                environment.update(
                    backbone_parameters=sum(p.numel() for p in model.base.parameters()),
                    language_adapters=0,
                    backbone_trainable=0,
                    prompt_length=len(collate.prefix),
                )
                save(directory / "summary" / "environment.json", environment)
                metrics = _train(plan, room, camera, source, directory)
                _evaluate(plan, room, camera, source, directory, metrics)
                metrics["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
            save(directory / "summary" / "metrics.json", metrics)
            write_text(
                directory / "summary" / "report.md",
                _report(run_id, variant, metrics, smoke),
            )
