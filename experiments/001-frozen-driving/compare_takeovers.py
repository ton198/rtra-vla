"""Repeat the first mixed and fully autonomous collections from one joint checkpoint.

Both runs use the original training roads. This experiment measures the immediate
effect of intervention, without fitting anything or changing the selected student.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from rtra_vla.data.schema import home
from rtra_vla.data.storage import save, write_text
from rtra_vla.imitation.episodes import collect, compare
from rtra_vla.imitation.evaluation import evaluation_plan
from rtra_vla.imitation.experiment import load_camera, open_course
from rtra_vla.imitation.training import fingerprint, restore
from rtra_vla.sim.archives import run_source
from rtra_vla.sim.record import trial


def _report(run_id: str, metrics: dict) -> str:
    """Label these collection counts explicitly as training-road measurements."""
    rows = [
        f"# {run_id}",
        "",
        "One fixed joint checkpoint on two sets of training resets. No updates.",
        "",
        "| Collection | Passes | Collisions | Departures | Teacher ticks |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, result in metrics["collections"].items():
        records = [r for task in result["results"].values() for r in task["records"]]
        counts = [
            sum(r[k] for r in records)
            for k in ("success", "collision", "offroad", "teacher_ticks", "steps")
        ]
        rows.append(
            f"| {name} | {counts[0]}/{len(records)} | {counts[1]} | {counts[2]} | {counts[3]}/{counts[4]} |"
        )
    return "\n".join(rows) + "\n"


def main() -> None:
    """Restore the immediately pre-collection weights, then reset simulator and history per case."""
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
    source = run_source(root / "runs" / topic, args.source)
    plan, origin = evaluation_plan(args.config, source, args.smoke)
    mixed = plan.schedule.teacher_probability[0]
    if not 0 < mixed < 1:
        parser.error("Expected a source with mixed first-round collection")
    before = json.loads((source / "summary/metrics.json").read_text())
    fit = before["stages"]["joint"]["fit"]
    if fit["parameters"] != before["stages"]["online-1"]["fit"]["initial_parameters"]:
        raise ValueError("Different weights before first collection")
    conditions = {"mixed": mixed, "autonomous": 0.0}
    seed = plan.schedule.seed
    # First online stage follows decoder and joint in the training schedule.
    index = list(before["stages"]).index("online-1")
    cfg = {
        "source": origin,
        "joint_sha256": fit["sha256"],
        "port": args.port,
        "conditions": conditions,
        "collection_seed": [seed, index],
        "simulation": plan.simulation(),
        "camera": plan.camera(),
    }
    with trial(root, topic, args.run_id, cfg, seed) as directory:
        camera = load_camera(root, plan)
        camera.model.requires_grad_(False)
        restore(source / "checkpoints/joint.pt", fit["sha256"], camera, plan.prompt)
        metrics = {"parameters": fit["parameters"], "collections": {}, "excluded": 0}
        summary = directory / "summary"
        with open_course(root, plan, args.port, directory, camera) as room:
            for mode, probability in conditions.items():
                if fingerprint(camera.model) != fit["parameters"]:
                    raise RuntimeError("Expected identical joint parameters")
                results, samples = collect(
                    room,
                    camera,
                    plan.pilot.train_scenes,
                    directory / "artifacts" / mode,
                    probability=probability,
                    rng=np.random.default_rng(cfg["collection_seed"]),
                )
                metrics["collections"][mode] = {
                    "results": results,
                    "actions": compare(samples),
                }
                save(summary / "metrics.json", metrics)
                del samples
        if fingerprint(camera.model) != fit["parameters"]:
            raise RuntimeError("Unexpected update during paired collection")
        write_text(summary / "report.md", _report(args.run_id, metrics))


if __name__ == "__main__":
    main()
