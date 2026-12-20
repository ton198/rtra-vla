"""Measure pedal cancellation on an existing model without fitting or reselecting it.

Use the same action weights twice. Each mode drives its own CARLA trajectory
with the corresponding executed controls in history. The unmodified training
and held-out scores stay in their original run.
"""

import json
from dataclasses import asdict, replace
from pathlib import Path

from rtra_vla.data.schema import Layout
from rtra_vla.data.storage import save, write_text
from rtra_vla.planner.controls import exclusive_pedals
from rtra_vla.planner.record import trial

from .config import Plan, Schedule
from .episodes import autonomous
from .experiment import load_camera, open_course
from .training import fingerprint, restore


def evaluation_plan(path: Path, source: Path, smoke: bool) -> tuple[Plan, dict]:
    """Require the same camera, teacher and courses and a completed student selection."""
    summary = source / "summary"
    info = json.loads((summary / "run.json").read_text())
    cfg = json.loads((summary / "config.json").read_text())
    if (
        info["status"] != "success"
        or info["run_id"] != source.name
        or "demonstrations" not in cfg
    ):
        raise ValueError(f"Expected a completed student at {source}")
    plan = Plan.load(path, cfg["variant"], smoke)
    if cfg["simulation"] != plan.simulation() or cfg["camera"] != plan.camera():
        raise ValueError("Source camera or simulation contract mismatch")
    # Initial checkpoints always submitted the decoded controls directly.
    actuation = cfg["schedule"].get("actuation", Schedule.actuation)
    if actuation != plan.schedule.actuation:
        raise ValueError("Source execution mode mismatch")
    if cfg["schedule"]["teacher_probability"] != plan.schedule.teacher_probability:
        raise ValueError("Source intervention schedule mismatch")
    if cfg["schedule"].get("pair_weight") != plan.schedule.pair_weight:
        raise ValueError("Source paired training condition mismatch")
    if (
        cfg["schedule"].get("deterministic_updates", Schedule.deterministic_updates)
        != plan.schedule.deterministic_updates
    ):
        raise ValueError("Source update mode mismatch")
    metrics = json.loads((summary / "metrics.json").read_text())
    selected = metrics["selected"]
    if metrics["sha256"] != metrics["stages"][selected]["fit"]["sha256"]:
        raise ValueError("The selected checkpoint differs from its training stage")
    reference = plan.pre_joint_stage
    return plan, {
        "run_id": source.name,
        "git_sha": info["git_sha"],
        "variant": cfg["variant"],
        "selected": selected,
        "demonstrations": cfg["demonstrations"],
        "sha256": metrics["sha256"],
        f"{reference}_sha256": metrics["stages"][reference]["fit"]["sha256"],
    }


def _report(run_id: str, metrics: dict) -> str:
    """Summarize independent autonomous rollouts by source, split and actuator."""
    text = [
        f"# {run_id}",
        "",
        "Fixed checkpoints. No teacher takeover and no model update.",
        "Unchanged control values and net pedal requests are evaluated on separate resets.",
        "The pre-joint check uses training roads. Only the locked student has held-out results.",
        "",
        "| Checkpoint | Split | Actuation | Successes | Contacts | Departures | Both pedals |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for stage, item in metrics["checks"].items():
        for mode, comparison in item["modes"].items():
            results = comparison["results"].values()
            passes, total, crashes, departures, dual = [
                sum(r[k] for r in results)
                for k in (
                    "successes",
                    "episodes",
                    "collisions",
                    "departures",
                    "conflicts",
                )
            ]
            text.append(
                f"| {stage} | {item['split']} | {mode} | {passes}/{total} | {crashes} | {departures} | {dual} |"
            )
    return "\n".join(text) + "\n"


def evaluate_actuation(
    root: Path,
    config: Path,
    source_id: str,
    run_id: str,
    port: int,
    smoke: bool,
) -> None:
    """Replay the pre-joint weights on selection roads and the locked student on held-out roads."""
    topic = config.resolve().parent.name
    source = root / "runs" / topic / Layout(root, source_id).version
    plan, origin = evaluation_plan(config, source, smoke)
    cfg = plan.schedule
    settings = {
        "source": origin,
        "simulation": plan.simulation(),
        "camera": plan.camera(),
        "schedule": asdict(cfg),
        "port": port,
        "modes": ["raw", "net"],
    }
    reference = plan.pre_joint_stage
    checks = [
        (
            reference,
            "train",
            plan.pilot.train_scenes[: cfg.selection_roads],
            origin[f"{reference}_sha256"],
        ),
        ("student", "held_out", plan.pilot.validation_scenes, origin["sha256"]),
    ]
    with trial(root, topic, run_id, settings, cfg.seed) as directory:
        camera = load_camera(root, plan)
        camera.model.requires_grad_(False)
        metrics = {"checks": {}, "excluded": 0}
        with open_course(root, plan, port, directory, camera) as room:
            for name, split, scenes, checksum in checks:
                restore(
                    source / "checkpoints" / f"{name}.pt",
                    checksum,
                    camera,
                    plan.sft.prompt,
                )
                before = fingerprint(camera.model)
                row = {"split": split, "parameters": before, "modes": {}}
                metrics["checks"][name] = row
                for mode, actuator in (("raw", None), ("net", exclusive_pedals)):
                    result = autonomous(
                        room,
                        replace(camera, actuator=actuator),
                        scenes,
                        directory / "artifacts" / f"{name}-{mode}",
                        cfg.seed,
                    )
                    if mode == "net" and any(
                        item["conflicts"] for item in result["results"].values()
                    ):
                        raise RuntimeError("Conflicting net pedals")
                    if before != fingerprint(camera.model):
                        raise RuntimeError("Actuation comparison changed weights")
                    row["modes"][mode] = result
                    save(directory / "summary" / "metrics.json", metrics)
        write_text(directory / "summary" / "report.md", _report(run_id, metrics))
