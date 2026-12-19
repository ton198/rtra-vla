"""Replay recorded straight-road controls in CARLA without recomputing the policy.

This experiment isolates simulator response to the pedal pair. It has no access
to held-out roads, and cannot estimate the score of a closed-loop camera.
"""

import argparse
from pathlib import Path

from rtra_vla.data.schema import Action, Layout, home
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import read, save, write_text
from rtra_vla.imitation.config import Plan
from rtra_vla.planner.controls import exclusive_pedals
from rtra_vla.planner.record import trial
from rtra_vla.sim.carla_world import CarlaWorld


def replay(world: CarlaWorld, scene: int, commands: list[Action]) -> dict:
    """Execute a fixed command sequence, preserving early termination and speed in m/s."""
    start = world.reset(scene)
    speeds = []
    distance = 0.0
    for cmd in commands:
        step = world.step(cmd)
        speeds.append(step.observation.speed_mps)
        distance += step.progress_m
        if step.done:
            break
    return {
        "initial_mps": start.speed_mps,
        "next_speeds_mps": speeds,
        "distance_m": distance,
        "final_mps": speeds[-1],
        "steps": len(speeds),
        "collision": step.collision,
        "offroad": step.offroad,
    }


def check(world: CarlaWorld, scene: int, path: Path, ticks: int) -> dict:
    """Vary only the submitted controls, starting each arm with a fresh empty road."""
    rows = read(path)
    if len(rows) != ticks or any(row["clearance_m"] is not None for row in rows):
        raise ValueError(f"Expected an entire unobstructed training reset at {path}")
    raw = [tuple(row["command"]) for row in rows]
    results = {
        "raw": replay(world, scene, raw),
        "no_brake": replay(world, scene, [(s, t, 0, r) for s, t, _, r in raw]),
        "no_steer": replay(world, scene, [(0, t, b, r) for _, t, b, r in raw]),
        "net": replay(world, scene, [exclusive_pedals(cmd) for cmd in raw]),
    }
    speeds = results["raw"]["next_speeds_mps"]
    error = max(abs(a - b["next_speed_mps"]) for a, b in zip(speeds, rows, strict=True))
    return {
        "input_sha256": sha256(path),
        "peak_brake": max(cmd[2] for cmd in raw),
        "max_reproduction_error_mps": error,
        "arms": results,
    }


def main() -> None:
    """Pin the source run IDs and write a standalone local physics comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--demo", required=True)
    parser.add_argument("--students", nargs="+", required=True)
    args = parser.parse_args()
    root = home()
    folder = Path(__file__).resolve().parent
    plan = Plan.load(folder / "train.toml", "demonstrate", False)
    pilot = plan.pilot
    clips = {args.demo: "train", **{name: "select-decoder" for name in args.students}}
    if len(clips) != len(args.students) + 1:
        raise ValueError("Use distinct expert and student runs")
    paths = {
        name: root
        / "runs"
        / folder.name
        / Layout(root, name).version
        / "artifacts"
        / part
        for name, part in clips.items()
    }
    scenes = pilot.train_scenes[: plan.schedule.selection_roads]
    settings = {
        "port": args.port,
        "simulation": plan.simulation(),
        "sources": clips,
        "scenes": scenes,
        "command_modes": ["raw", "no_brake", "no_steer", "net"],
    }
    with trial(
        root, folder.name, args.run_id, settings, plan.schedule.seed
    ) as directory:
        records = {}
        with CarlaWorld(args.port, pilot.dt, None, pilot.timeout) as world:
            if world.map_name.split("/")[-1] != pilot.map_name:
                raise ValueError("Wrong map for trace check")
            world.launch_mps = pilot.course.launch_mps
            save(
                directory / "summary" / "environment.json",
                {
                    "carla": world.version,
                    "map": world.map_name,
                    "roads": world.straight_roads(scenes),
                    "rendered": False,
                },
            )
            for source, path in paths.items():
                records[source] = {
                    str(scene): check(
                        world,
                        scene,
                        path / f"{scene}-straight.jsonl",
                        pilot.course.lessons[0].horizon,
                    )
                    for scene in scenes
                }
        metrics = {
            "records": records,
            "excluded": 0,
            "resets": len(paths) * len(scenes) * 4,
        }
        save(directory / "summary" / "metrics.json", metrics)
        report = [
            "# Fixed commands in CARLA",
            "",
            "Training roads only. No closed-loop claims.",
            "",
            "| Source | Scene | Raw m/s | No brake m/s | No steering m/s | Net m/s |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for name, items in records.items():
            for scene, row in items.items():
                cells = " | ".join(
                    f"{v['final_mps']:.4f}" for v in row["arms"].values()
                )
                report.append(f"| {name} | {scene} | {cells} |")
        write_text(directory / "summary" / "report.md", "\n".join(report) + "\n")


if __name__ == "__main__":
    main()
