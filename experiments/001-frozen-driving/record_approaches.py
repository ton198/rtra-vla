"""Render paired training drives and measure a frozen baseline on those same prefixes.

The student only reads recordings after the paired reset has completed. Subsequent
imitation jobs may consume this run's training archive but never its predictions.
"""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.data.storage import save, write_text
from rtra_vla.imitation.approaches import assess_approaches, record_approaches
from rtra_vla.imitation.evaluation import evaluation_plan
from rtra_vla.imitation.experiment import demonstration_source, load_camera, open_course
from rtra_vla.imitation.training import fingerprint, restore
from rtra_vla.sim.archives import run_source
from rtra_vla.sim.record import trial


def main() -> None:
    """Pin a training-only prefix set to the original demo manifest and a reference camera."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    root = home()
    topic = Path(__file__).resolve().parent.name
    parent = root / "runs" / topic
    source = run_source(parent, args.source)
    plan, origin = evaluation_plan(args.config, source, args.smoke)
    demos = run_source(parent, origin["demonstrations"]["id"])
    if demonstration_source(demos, plan) != origin["demonstrations"]:
        raise ValueError("Source expert archive has changed")
    scenes = plan.pilot.train_scenes
    cfg = {
        "variant": "approaches",
        "source": origin,
        "demonstrations": origin["demonstrations"],
        "camera": plan.camera(),
        "simulation": plan.simulation(),
        "port": args.port,
    }
    with trial(root, topic, args.run_id, cfg, plan.schedule.seed) as directory:
        camera = load_camera(root, plan)
        camera.model.requires_grad_(False)
        restore(
            source / "checkpoints/student.pt", origin["sha256"], camera, plan.prompt
        )
        artifacts = directory / "artifacts"
        with open_course(root, plan, args.port, directory, camera) as room:
            files = record_approaches(room, scenes, demos, artifacts / "approaches")
        metrics = {
            "parameters": fingerprint(camera.model),
            "excluded": 0,
            "files": files,
        }
        summary = directory / "summary"
        save(summary / "metrics.json", metrics)
        paired = assess_approaches(
            camera, demos, directory, room.exercises, scenes, artifacts
        )
        if fingerprint(camera.model) != metrics["parameters"]:
            raise RuntimeError("Baseline changed while replaying matched controls")
        metrics["paired_selected"] = paired
        save(summary / "metrics.json", metrics)
        scores = paired["all"]
        write_text(
            summary / "report.md",
            f"# {args.run_id}\n\n{len(files)} additional CARLA resets on training roads. "
            f"{scores['pairs']} matched decisions. Commands replayed from the original expert runs. "
            "Labels are the expert on each actual state.\n\n"
            f"Mean far minus near pedal effort was {scores['teacher_difference']:.5f} for the expert "
            f"and {scores['student_difference']:.5f} for the locked baseline.\n",
        )


if __name__ == "__main__":
    main()
