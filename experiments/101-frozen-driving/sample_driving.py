"""Compare single-path Qwen sampling with the same stage's archived greedy drives.

Use the original held-out CARLA recordings and fresh autonomous resets. This
experiment does not fit weights, reselect checkpoints or change the skill.
"""

import argparse
import json
import logging
from pathlib import Path

from rtra_vla.data.schema import Layout, home
from rtra_vla.data.storage import save, write_text
from rtra_vla.imitation.episodes import autonomous, compare, replay_demonstrations
from rtra_vla.imitation.evaluation import evaluation_plan
from rtra_vla.imitation.experiment import demonstration_source, load_camera, open_course
from rtra_vla.imitation.training import fingerprint, restore
from rtra_vla.planner.record import trial


def report(run_id: str, metrics: dict) -> str:
    """Separate equal-clip expert errors from autonomous passes and repetition counts."""
    rows = [
        f"# {run_id}",
        "",
        "Archived greedy and fresh single-path Qwen sampling on the same weights.",
        "Repeats count identical adjacent token arrays within episodes.",
        "Replay MAE averages normalized action errors equally across expert clips.",
        "Autonomous episodes use independent CARLA resets without expert takeover.",
        "",
        "| Mode | Replay MAE | Replay repeats | Autonomous repeats | Passes | Collisions | Departures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in ("greedy", "qwen"):
        matched = metrics[mode]["matched"]
        evaluation = metrics[mode]["evaluation"]
        actions = evaluation["actions"]
        results = evaluation["results"].values()
        passed, total, crashes, departures = [
            sum(r[k] for r in results)
            for k in ("successes", "episodes", "collisions", "departures")
        ]
        rows.append(
            f"| {mode} | {matched['normalized_mae']:.5f} | "
            f"{matched['repeated']}/{matched['with_history']} | "
            f"{actions['repeated']}/{actions['with_history']} | "
            f"{passed}/{total} | {crashes} | {departures} |"
        )
    return "\n".join(rows) + "\n"


def evaluate(source_id: str, stage: str, run_id: str, port: int, smoke: bool) -> None:
    """Check the source stage and RGB manifest before sampling one continuous seeded stream."""
    root = home()
    experiment = Path(__file__).resolve().parent
    parent = root / "runs" / experiment.name
    source = parent / Layout(root, source_id).version
    plan, origin = evaluation_plan(experiment / "sampling.toml", source, smoke)
    summary = source / "summary"
    previous = json.loads((summary / "config.json").read_text())
    if previous["schedule"].get("decoding", "greedy") != "greedy":
        raise ValueError("Expected an archived greedy control")
    baseline = json.loads((summary / "metrics.json").read_text())["stages"][stage]
    demos = parent / Layout(root, origin["demonstrations"]["id"]).version
    if demonstration_source(demos, plan) != origin["demonstrations"]:
        raise ValueError("Source expert archive has changed")
    settings = {
        "source": origin,
        "stage": stage,
        "stage_sha256": baseline["fit"]["sha256"],
        "camera": plan.camera(),
        "simulation": plan.simulation(),
        "decoding": plan.schedule.decoding,
        "port": port,
    }
    scenes = plan.pilot.validation_scenes
    seed = plan.schedule.seed
    with trial(root, experiment.name, run_id, settings, seed) as directory:
        camera = load_camera(root, plan)
        camera.model.requires_grad_(False)
        if camera.sampler is None:
            raise ValueError("Expected Qwen sampling")
        restore(
            source / "checkpoints" / f"{stage}.pt",
            settings["stage_sha256"],
            camera,
            plan.sft.prompt,
        )
        before = fingerprint(camera.model)
        if before != baseline["fit"]["parameters"]:
            raise ValueError("Mismatched source parameters")
        artifacts = directory / "artifacts"
        out = directory / "summary"
        metrics = {
            "greedy": {key: baseline[key] for key in ("matched", "evaluation")},
            "qwen": {},
            "parameters": before,
            "excluded": 0,
        }
        with open_course(root, plan, port, directory, camera) as room:
            matched = compare(
                replay_demonstrations(
                    camera,
                    demos,
                    "held_out",
                    scenes,
                    room.exercises,
                    artifacts / "replay",
                )
            )
            if (
                matched["by_clip"].keys() != baseline["matched"]["by_clip"].keys()
                or matched["frames"] != baseline["matched"]["frames"]
            ):
                raise ValueError("Held-out recording mismatch")
            metrics["qwen"]["matched"] = matched
            save(out / "metrics.json", metrics)
            metrics["qwen"]["evaluation"] = autonomous(
                room, camera, scenes, artifacts / "autonomous", seed
            )
        if fingerprint(camera.model) != before:
            raise RuntimeError("Evaluation changed action parameters")
        save(out / "metrics.json", metrics)
        write_text(out / "report.md", report(run_id, metrics))


def main() -> None:
    """Evaluate a named source stage with the standard h32 sampling configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--stage", choices=("joint", "online-1", "online-2"), default="online-1"
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    evaluate(args.source, args.stage, args.run_id, args.port, args.smoke)


if __name__ == "__main__":
    main()
