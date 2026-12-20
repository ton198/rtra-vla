"""Inspect extended stationary holds after selected training-road successes.

This diagnostic never changes selection or the underlying 30-step course score.
"""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.data.storage import save, write_text
from rtra_vla.imitation.evaluation import evaluation_plan
from rtra_vla.imitation.experiment import load_camera, open_course
from rtra_vla.imitation.holding import extend_stop
from rtra_vla.imitation.training import fingerprint, restore
from rtra_vla.sim.archives import run_source
from rtra_vla.sim.record import trial


def main() -> None:
    """Restore one locked camera and repeat specified accepted stops with a longer tail."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--scenes", nargs="+", type=int, required=True)
    parser.add_argument("--lead-m", type=int, required=True)
    parser.add_argument("--extra-steps", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    root = home()
    topic = Path(__file__).resolve().parent.name
    source = run_source(root / "runs" / topic, args.source)
    plan, origin = evaluation_plan(args.config, source, False)
    stage = origin["selected"]
    case = f"stop-{args.lead_m}"
    base = json.loads((source / "summary/metrics.json").read_text())
    scores = base["stages"][stage]["selection"]["results"][case]["records"]
    horizon = next(
        lesson.horizon
        for lesson in plan.pilot.course.lessons
        if lesson.lead_m == args.lead_m
    )
    allowed = {
        r["scene"]
        for r in scores
        if r["success"] and r["teacher_ticks"] == 0 and r["steps"] == horizon
    }
    if (
        not set(args.scenes) <= allowed
        or len(set(args.scenes)) != len(args.scenes)
        or args.extra_steps < 1
    ):
        parser.error(
            "Expected distinct successful autonomous training stops and a positive extension"
        )
    cfg = {
        "port": args.port,
        "source": origin,
        "camera": plan.camera(),
        "schedule": asdict(plan.schedule),
        "simulation": plan.simulation(),
        "scenes": args.scenes,
        "case": case,
        "extra_steps": args.extra_steps,
    }
    with trial(root, topic, args.run_id, cfg, plan.schedule.seed) as directory:
        camera = load_camera(root, plan)
        camera.model.requires_grad_(False)
        restore(
            source / "checkpoints/student.pt", origin["sha256"], camera, plan.prompt
        )
        before = fingerprint(camera.model)
        metrics = {"parameters": before, "records": [], "excluded": 0}
        with open_course(root, plan, args.port, directory, camera) as circuit:
            world = circuit.world
            world.launch_mps = plan.pilot.course.launch_mps
            world.lead_m = args.lead_m
            for scene in args.scenes:
                name = f"{scene}-{case}"
                record = extend_stop(
                    world,
                    camera,
                    scene,
                    source / "artifacts" / f"select-{stage}" / name,
                    directory / "artifacts" / name,
                    horizon,
                    args.extra_steps,
                )
                metrics["records"].append(record)
                save(directory / "summary/metrics.json", metrics)
        if before != fingerprint(camera.model):
            raise RuntimeError("Unexpected update during extended hold")
        held = sum(r["held"] for r in metrics["records"])
        write_text(
            directory / "summary/report.md",
            f"# Extended stops\n\n{held}/{len(args.scenes)} held for another {args.extra_steps} ticks after the original success. Training roads only.\n",
        )


if __name__ == "__main__":
    main()
