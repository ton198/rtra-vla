"""Run paired original-prompt and driving-skill experiments on a frozen Qwen3-VL.

Select action weights on training roads before opening any held-out recordings.
Keep every stage for planned comparisons of autonomous behavior and matched states.
Optional matched approaches supply real training-only control prefixes.
"""

import json
import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import transformers

from rtra_vla.data.schema import Layout
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import save, write_text
from rtra_vla.data.tokenization import REVISION
from rtra_vla.planner.controls import TESLA, Controller, exclusive_pedals
from rtra_vla.planner.course import ranking, syllabus
from rtra_vla.planner.record import trial
from rtra_vla.sft.experiment import load_model
from rtra_vla.sft.windows import Collator
from rtra_vla.sim.carla_world import CarlaWorld

from .approaches import assess_approaches, paired_replay
from .config import Plan
from .episodes import Circuit, autonomous, collect, compare, replay_demonstrations
from .policy import Camera, HistoryDropout, QwenSampler
from .training import (
    MatchedPairs,
    action_state,
    deterministic_kernels,
    fingerprint,
    fit,
    initialize_output,
    restore,
)

logger = logging.getLogger(__name__)


def demonstration_source(path: Path, plan: Plan) -> dict:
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


def _paired_source(path: Path, plan: Plan, demonstrations: dict) -> dict:
    """Pin a verified training-only archive to the same CARLA setup and expert drives."""
    summary = path / "summary"
    run = json.loads((summary / "run.json").read_text())
    cfg = json.loads((summary / "config.json").read_text())
    if (
        run["status"] != "success"
        or run["run_id"] != path.name
        or cfg.get("variant") != "approaches"
        or cfg["simulation"] != plan.simulation()
        or cfg["demonstrations"] != demonstrations
    ):
        raise ValueError(f"Unexpected matched recording source {path}")
    return {
        "id": path.name,
        "git_sha": run["git_sha"],
        "manifest_sha256": sha256(summary / "metrics.json"),
    }


def initialize_student(camera: Camera, plan: Plan, runs: Path) -> dict:
    """Load a pinned student under its original input contract before the first decision.

    Instructions, speed formatting and decision width may change. A smoke test can use a
    shortened course, but a real run must match the original simulation split.
    The returned provenance identifies the two MLPs before any optimizer step.
    """
    start = plan.schedule.warm_start
    if start is None:
        raise ValueError("Expected a pinned student")
    source = runs / start.run_id
    summary = source / "summary"
    info = json.loads((summary / "run.json").read_text())
    cfg = json.loads((summary / "config.json").read_text())
    metrics = json.loads((summary / "metrics.json").read_text())
    if (
        info["status"] != "success"
        or info["run_id"] != source.name
        or "demonstrations" not in cfg
    ):
        raise ValueError(f"Need a completed student at {source}")
    selected = start.stage or metrics["selected"]
    if selected not in metrics["stages"]:
        raise ValueError(f"Missing source stage {selected} at {source}")
    fit_info = metrics["stages"][selected]["fit"]
    if fit_info["sha256"] != start.sha256 or (
        start.stage is None and metrics["sha256"] != start.sha256
    ):
        raise ValueError(f"Unpinned selection at {source}")
    if not plan.smoke and cfg["simulation"] != plan.simulation():
        raise ValueError("Training and validation roads must match the source")
    old = cfg["camera"]
    mutable = {"prompt", "frame_question", "budget", "speed_format"}
    if {k: v for k, v in old.items() if k not in mutable} != {
        k: v for k, v in plan.camera().items() if k not in mutable
    }:
        raise ValueError("Incompatible camera architecture")
    original = replace(
        camera,
        decision_tokens=old["budget"],
        collate=Collator(
            camera.collate.processor,
            old["prompt"],
            *camera.collate.size,
            frame_question=old.get("frame_question"),
            plain_speed=old.get("speed_format") == "plain",
        ),
    )
    filename = f"{start.stage}.pt" if start.stage is not None else "student.pt"
    restore(source / "checkpoints" / filename, start.sha256, original, old["prompt"])
    before = fingerprint(camera.model)
    if before != fit_info["parameters"]:
        raise ValueError("Selected action parameters do not match the recorded stage")
    logger.info(
        "Loaded %s %s %s before generation. Encoder %s decoder %s",
        source.name,
        selected,
        start.sha256,
        before["encoder"],
        before["decoder"],
    )
    return {
        "run_id": source.name,
        "git_sha": info["git_sha"],
        "selected": selected,
        "source_selection": metrics["selected"],
        "sha256": start.sha256,
        "parameters": before,
        "camera": old,
        "optimizer": "fresh AdamW",
    }


def _evaluation_camera(camera: Camera, seed: int) -> Camera:
    """Restart sampling for each checkpoint comparison without advancing the training RNG."""
    if camera.sampler is None:
        return camera
    sampler = QwenSampler(
        camera.model.base.generation_config, camera.model.action_type.device, seed
    )
    return replace(camera, sampler=sampler)


def _train(
    plan: Plan,
    room: Circuit,
    camera: Camera,
    demos: Path,
    directory: Path,
    approaches: Path | None,
) -> dict:
    """Start from a verified student or warm up the decoder, then jointly fit and collect."""
    cfg = plan.schedule
    scenes = plan.pilot.train_scenes
    outputs = directory / "artifacts"
    checkpoints = directory / "checkpoints"
    initial = None
    if cfg.warm_start is not None:
        initial = initialize_student(camera, plan, directory.parent)
        save(directory / "summary" / "initialization.json", initial)
        torch.save(action_state(camera, plan.sft.prompt), checkpoints / "initial.pt")
    collector = camera
    if cfg.history_dropout:
        collector = replace(
            camera,
            dropout=HistoryDropout(
                cfg.history_dropout, np.random.default_rng([cfg.seed, 0, 1])
            ),
        )
    data = replay_demonstrations(
        collector, demos, "train", scenes, room.exercises, outputs / "teacher-train"
    )
    stages = {}
    rng = np.random.default_rng(cfg.seed)
    schedule = [("joint", cfg.joint, None)]
    if initial is None:
        schedule.insert(0, ("decoder", cfg.warmup, None))
    schedule.extend(
        (f"online-{i}", cfg.aggregate, p)
        for i, p in enumerate(cfg.teacher_probability, 1)
    )
    metrics = {"initial": compare(data), "stages": stages, "excluded": 0}
    if initial is not None:
        metrics["initialization"] = initial
    pairs = None
    if approaches is not None and cfg.pair_weight is not None:
        replay = paired_replay(
            camera, data, scenes, room.exercises, approaches, outputs / "paired-initial"
        )
        pairs = MatchedPairs(replay.examples, cfg.pair_weight)
        metrics["paired_initial"] = replay.scores
    for index, (name, budget, probability) in enumerate(
        schedule, start=int(initial is not None)
    ):
        stage = {"teacher_probability": probability}
        if probability is not None:
            results, samples = collect(
                room,
                collector,
                scenes,
                outputs / f"rollout-{name}",
                probability=probability,
                rng=np.random.default_rng([cfg.seed, index]),
            )
            stage["collection"] = {"results": results, "actions": compare(samples)}
            data.extend(samples)
        with deterministic_kernels(cfg.deterministic_updates):
            stage["fit"] = fit(
                camera,
                data,
                budget,
                rng,
                plan.sft.clip_norm,
                checkpoints / f"{name}.pt",
                plan.sft.prompt,
                pairs,
                brake_weight=cfg.brake_weight,
            )
        if (
            initial is not None
            and name == "joint"
            and stage["fit"]["initial_parameters"] != initial["parameters"]
        ):
            raise RuntimeError("Warm start changed before the first optimizer step")
        stage["selection"] = autonomous(
            room,
            _evaluation_camera(camera, cfg.seed),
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
    # Compare the unmodified source on held-out roads only after locking a trained stage.
    if initial is not None:
        stages["initial"] = {
            "fit": {
                "sha256": sha256(checkpoints / "initial.pt"),
                "initial_parameters": initial["parameters"],
                "parameters": initial["parameters"],
                "updates": 0,
            }
        }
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
        evaluation = _evaluation_camera(camera, plan.schedule.seed)
        stage["matched"] = compare(
            replay_demonstrations(
                evaluation,
                demos,
                "held_out",
                scenes,
                room.exercises,
                outputs / f"teacher-test-{name}",
            )
        )
        stage["evaluation"] = autonomous(
            room, evaluation, scenes, outputs / f"test-{name}", plan.schedule.seed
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
    if "paired_selected" in metrics:
        lines.extend(
            ["", "Matched training commands, recorded separately from held-out tests."]
        )
        for group, scores in metrics["paired_selected"].items():
            if scores["pairs"]:
                lines.append(
                    f"- {group} on {scores['pairs']} pairs. Far minus near pedal effort "
                    f"averaged {scores['student_difference']:.5f} for the student and "
                    f"{scores['teacher_difference']:.5f} for the expert."
                )
    lines.extend(
        [
            "",
            "These short simulations provide no evidence of real-time or public-road readiness.",
            "",
        ]
    )
    return "\n".join(lines)


def load_camera(root: Path, plan: Plan) -> Camera:
    """Construct the frozen camera. Training restores a pinned student before generating data."""
    torch.manual_seed(plan.schedule.seed)
    model, collate = load_model(root / "models" / REVISION, plan.sft)
    if plan.frame_question is not None or plan.schedule.plain_speed:
        collate = Collator(
            collate.processor,
            plan.sft.prompt,
            plan.sft.width,
            plan.sft.height,
            frame_question=plan.frame_question,
            plain_speed=plan.schedule.plain_speed,
        )
    if plan.schedule.initial_logits is not None:
        initialize_output(model, plan.schedule.initial_logits)
    model.project.requires_grad_(False)
    model.action_type.requires_grad_(False)
    actuator = exclusive_pedals if plan.schedule.actuation == "net" else None
    sampler = None
    if plan.schedule.decoding == "qwen":
        sampler = QwenSampler(
            model.base.generation_config, model.action_type.device, plan.schedule.seed
        )
        logger.info("Qwen sampling %s", sampler.settings)
    return Camera(
        model,
        collate,
        plan.sft.frames,
        actuator,
        decision_tokens=plan.schedule.decision_tokens,
        sampler=sampler,
    )


@contextmanager
def open_course(
    root: Path, plan: Plan, port: int, directory: Path, camera: Camera | None
) -> Iterator[Circuit]:
    """Verify a dedicated simulator and the road split, then record provenance once."""
    if not 1024 <= port <= 65533:
        raise ValueError("Invalid CARLA port")
    cfg = plan.schedule
    pilot = plan.pilot
    teacher = root / cfg.teacher
    if sha256(teacher) != cfg.teacher_sha256:
        raise ValueError("Expert checksum mismatch")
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
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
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
        if camera is not None:
            model = camera.model
            environment.update(
                backbone_parameters=sum(p.numel() for p in model.base.parameters()),
                language_adapters=sum(
                    "lora_" in k for k, _ in model.base.named_parameters()
                ),
                backbone_trainable=sum(
                    p.numel() for p in model.base.parameters() if p.requires_grad
                ),
                prompt_length=len(camera.collate.prefix),
                sampling=camera.sampler.settings if camera.sampler else None,
            )
        save(directory / "summary" / "environment.json", environment)
        yield room


def run(
    root: Path,
    config: Path,
    run_id: str,
    port: int,
    variant: str,
    demos: str | None,
    smoke: bool,
    paired_id: str | None = None,
) -> None:
    """Claim a new run, verify assets and conduct one camera course on a dedicated port."""
    if (variant == "demonstrate") != (demos is None):
        raise ValueError(
            "Need a dedicated port and a demonstration ID only for students"
        )
    plan = Plan.load(config, variant, smoke)
    cfg = plan.schedule
    if cfg.pair_weight is not None and paired_id is None:
        raise ValueError("Paired training requires --approaches")
    if paired_id is not None and demos is None:
        raise ValueError("Approach replay requires a student and its demonstrations")
    pilot = plan.pilot
    topic = config.resolve().parent.name
    settings = {
        "variant": variant,
        "simulation": plan.simulation(),
        "port": port,
        "schedule": asdict(cfg),
    }
    approaches = None
    if demos is not None:
        source = root / "runs" / topic / Layout(root, demos).version
        settings.update(
            camera=plan.camera(), demonstrations=demonstration_source(source, plan)
        )
        if paired_id is not None:
            approaches = root / "runs" / topic / Layout(root, paired_id).version
            settings["approaches"] = _paired_source(
                approaches, plan, settings["demonstrations"]
            )
            settings["approaches"]["used_in_training"] = cfg.pair_weight is not None
    with trial(root, topic, run_id, settings, cfg.seed) as directory:
        camera = load_camera(root, plan) if demos is not None else None
        with open_course(root, plan, port, directory, camera) as room:
            if camera is None:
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
                metrics = _train(plan, room, camera, source, directory, approaches)
                _evaluate(plan, room, camera, source, directory, metrics)
                if approaches is not None:
                    # _evaluate restores the locked student. Regenerate its own token history.
                    metrics["paired_selected"] = assess_approaches(
                        camera,
                        source,
                        approaches,
                        room.exercises,
                        pilot.train_scenes,
                        directory / "artifacts",
                    )
                metrics["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
            save(directory / "summary" / "metrics.json", metrics)
            write_text(
                directory / "summary" / "report.md",
                _report(run_id, variant, metrics, smoke),
            )
