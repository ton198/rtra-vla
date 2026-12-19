"""Evaluate a locked camera on a second CARLA map without adaptation or selection.

Source validation and weight restoration use the original training configuration.
Only the road list and the absolute count for the same pass fraction change.
"""

import math
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from rtra_vla.data.schema import Layout
from rtra_vla.data.storage import save, write_text
from rtra_vla.planner.course import summary
from rtra_vla.planner.record import trial

from .config import Plan
from .episodes import autonomous
from .evaluation import evaluation_plan
from .experiment import load_camera, open_course
from .training import fingerprint, restore


@dataclass(frozen=True)
class Transfer:
    """Distinct even scene IDs on a new map, reserving a separate integration route."""

    map_name: str
    scenes: list[int]
    smoke_scene: int

    def __post_init__(self) -> None:
        """Reject malformed, duplicate or odd IDs which would change the lead vehicle."""
        all_scenes = [*self.scenes, self.smoke_scene]
        if (
            not isinstance(self.map_name, str)
            or not self.map_name.isalnum()
            or not self.scenes
            or any(type(i) is not int or i < 0 or i % 2 for i in all_scenes)
            or len(set(all_scenes)) != len(all_scenes)
        ):
            raise ValueError("Require a named town and unique even scene IDs")

    def apply(self, source: Plan) -> Plan:
        """Remove all training routes, preserve per-episode thresholds and round up the pass quota."""
        pilot = source.pilot
        if self.map_name.casefold() == pilot.map_name.casefold():
            raise ValueError("Transfer requires a different town")
        scenes = [self.smoke_scene] if source.smoke else list(self.scenes)
        required = math.ceil(
            pilot.course.min_passes * len(scenes) / len(pilot.validation_scenes)
        )
        target = replace(
            pilot,
            map_name=self.map_name,
            train_scenes=[],
            validation_scenes=scenes,
            course=replace(pilot.course, min_passes=required),
        )
        return replace(source, pilot=target)


def _report(run_id: str, metrics: dict) -> str:
    """Show separate teacher and student resets per task, retaining all failures."""
    rows = [
        f"# {run_id}",
        "",
        "Transfer with a locked student. No optimization or student interventions.",
        "The expert drives separate reference episodes.",
        "",
        "| Driver | Task | Passes | Collisions | Departures |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for driver in ("student", "expert"):
        for case, result in metrics[driver]["results"].items():
            rows.append(
                f"| {driver} | {case} | {result['successes']}/{result['episodes']} "
                f"| {result['collisions']} | {result['departures']} |"
            )
    return "\n".join(rows) + "\n"


def evaluate_transfer(
    root: Path,
    config: Path,
    roads: Path,
    source_id: str,
    run_id: str,
    port: int,
    smoke: bool,
) -> None:
    """Drive on a separate map first, then record the expert reference on the same roads."""
    topic = config.resolve().parent.name
    source = root / "runs" / topic / Layout(root, source_id).version
    original, origin = evaluation_plan(config, source, smoke)
    with roads.open("rb") as stream:
        transfer = Transfer(**tomllib.load(stream))
    plan = transfer.apply(original)
    scenes = plan.pilot.validation_scenes
    settings = {
        "source": origin,
        "simulation": plan.simulation(),
        "camera": plan.camera(),
        "schedule": asdict(plan.schedule),
        "port": port,
    }
    seed = plan.schedule.seed
    with trial(root, topic, run_id, settings, seed) as directory:
        camera = load_camera(root, plan)
        camera.model.requires_grad_(False)
        restore(
            source / "checkpoints/student.pt", origin["sha256"], camera, plan.sft.prompt
        )
        before = fingerprint(camera.model)
        output = directory / "artifacts"
        results_file = directory / "summary" / "metrics.json"
        with open_course(root, plan, port, directory, camera) as room:
            metrics = {
                "parameters": before,
                "excluded": 0,
                "student": autonomous(room, camera, scenes, output / "student", seed),
            }
            save(results_file, metrics)
            expert = room.demonstrate(scenes, output / "expert")
            records = expert["results"]["records"]
            expert["results"] = {
                item.case.name: summary(
                    [r for r in records if r["case"] == item.case.name], room.course
                )
                for item in room.exercises
            }
            metrics["expert"] = expert
            if fingerprint(camera.model) != before:
                raise RuntimeError("Transfer changed the student weights")
            save(results_file, metrics)
        write_text(directory / "summary/report.md", _report(run_id, metrics))
