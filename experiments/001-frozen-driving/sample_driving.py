"""Evaluate prediction-first driving at h32 on a frozen Qwen stage.

Replay one recording for prompt inspection or evaluate the full CARLA course.
Verify the original camera contract before changing the prompt or omitting past text.
"""

import argparse
import json
import logging
import os
from dataclasses import replace
from pathlib import Path

import torch

from rtra_vla.data.schema import home
from rtra_vla.data.storage import save, write_text
from rtra_vla.imitation.episodes import (
    autonomous,
    compare,
    read_demonstration,
    replay_demonstrations,
    replay_recordings,
)
from rtra_vla.imitation.evaluation import evaluation_plan
from rtra_vla.imitation.experiment import demonstration_source, load_camera, open_course
from rtra_vla.imitation.policy import Camera
from rtra_vla.imitation.training import Sample, fingerprint, restore
from rtra_vla.sim.archives import run_source
from rtra_vla.sim.record import trial


def response_stats(samples: list[Sample], camera: Camera) -> dict:
    """Count visible content only and distinguish sampled stops from guard-limit hits."""
    lengths = [s.decision.window.decisions[-1].numel() for s in samples]
    return {
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "mean_tokens": sum(lengths) / len(lengths),
        "limit_hits": lengths.count(camera.decision_tokens) if camera.eos_ids else None,
    }


def preview(camera: Camera, demos: Path, clip: str, directory: Path) -> dict:
    """Run one manifest-verified recording with executed teacher actions and no simulator."""
    manifest = json.loads((demos / "summary/metrics.json").read_text())["held_out"][
        "files"
    ]
    if clip not in manifest:
        raise ValueError(f"Unknown held-out clip {clip}")
    recording = read_demonstration(
        demos / "artifacts/held_out", clip, manifest, camera.collate.size
    )
    output = directory / "artifacts/replay"
    output.mkdir()
    samples = replay_recordings(camera, [recording], output)
    return {"matched": compare(samples), "response": response_stats(samples, camera)}


def report(run_id: str, metrics: dict) -> str:
    """Separate equal-clip expert errors from autonomous passes and repetition counts."""
    if "greedy" not in metrics:
        score = metrics["qwen"]["matched"]
        stats = metrics["qwen"]["response"]
        return (
            f"# {run_id}\n\n"
            f"Recorded expert drive only. No autonomous evaluation.\n\n"
            f"Frames {score['frames']}, repeats {score['repeated']}/{score['with_history']}, "
            f"normalized MAE {score['normalized_mae']:.5f}.\n\n"
            f"Response tokens {stats['min_tokens']} to {stats['max_tokens']}, "
            f"mean {stats['mean_tokens']:.1f}. Limit hits {stats['limit_hits']}.\n"
        )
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


def evaluate(
    source_id: str,
    stage: str,
    run_id: str,
    port: int | None,
    smoke: bool,
    clip: str | None,
    prompt_file: str | None,
    max_tokens: int | None,
    direct: str | None,
    decision_history: str | None,
) -> None:
    """Check the source stage and RGB manifest before sampling one continuous seeded stream."""
    root = home()
    experiment = Path(__file__).resolve().parent
    parent = root / "runs" / experiment.name
    source = run_source(parent, source_id)
    plan, origin = evaluation_plan(experiment / "sampling.toml", source, smoke)
    summary = source / "summary"
    previous = json.loads((summary / "config.json").read_text())
    if previous["schedule"].get("decoding", "greedy") != "greedy":
        raise ValueError("Expected an archived greedy control")
    baseline = json.loads((summary / "metrics.json").read_text())["stages"][stage]
    demos = run_source(parent, origin["demonstrations"]["id"])
    if demonstration_source(demos, plan) != origin["demonstrations"]:
        raise ValueError("Source expert archive has changed")
    contract = plan.camera()
    if decision_history is not None:
        prompt_file = "driving_decision.txt"
        contract["history_text"] = decision_history == "with"
        contract["speed_format"] = "plain"
    elif direct is not None:
        prompt_file = "direct_forecast.txt"
        contract["speed_format"] = direct
    if prompt_file is not None:
        contract["prompt"] = (experiment / prompt_file).read_text().strip()
    if max_tokens is not None:
        contract["training_budget"] = contract.pop("budget")
        contract["max_tokens"] = max_tokens
        contract["termination"] = "eos"
        contract["readout"] = "last_content_token"
    settings = {
        "prompt_file": prompt_file,
        "source": origin,
        "stage": stage,
        "stage_sha256": baseline["fit"]["sha256"],
        "camera": contract,
        "clip": clip,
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
            plan.prompt,
        )
        before = fingerprint(camera.model)
        if before != baseline["fit"]["parameters"]:
            raise ValueError("Mismatched source parameters")
        if max_tokens is not None:
            camera = camera.natural_response(contract["prompt"], max_tokens)
        elif prompt_file is not None:
            camera = camera.with_prompt(
                contract["prompt"], plain_speed=contract.get("speed_format") == "plain"
            )
        if "history_text" in contract:
            camera = replace(camera, history_text=contract["history_text"])
        artifacts = directory / "artifacts"
        out = directory / "summary"
        if clip is not None:
            save(
                out / "environment.json",
                {
                    "sampling": camera.sampler.settings,
                    "eos_ids": camera.eos_ids,
                    "gpu": torch.cuda.get_device_name(camera.model.action_type.device),
                    "gpu_selection": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "cuda": torch.version.cuda,
                },
            )
            sampled = preview(camera, demos, clip, directory)
            metrics = {"qwen": sampled, "parameters": before, "excluded": 0}
        else:
            metrics = {
                "greedy": {key: baseline[key] for key in ("matched", "evaluation")},
                "qwen": {},
                "parameters": before,
                "excluded": 0,
            }
            with open_course(root, plan, port, directory, camera) as room:
                samples = replay_demonstrations(
                    camera,
                    demos,
                    "held_out",
                    scenes,
                    room.exercises,
                    artifacts / "replay",
                )
                matched = compare(samples)
                metrics["qwen"]["response"] = response_stats(samples, camera)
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
    """Keep the h32 prediction prompt by default and allow explicit historical controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--stage", choices=("joint", "online-1", "online-2"), default="online-1"
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--port", type=int, help="Full replay and autonomous resets")
    target.add_argument("--clip", help="Replay only this held-out recording")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fixed",
        dest="prompt_file",
        action="store_const",
        const=None,
        help="Reproduce the original h32 prompt and decoder",
    )
    mode.add_argument(
        "--max-tokens",
        type=int,
        help="Use the historical natural response prompt and stop at EOS or this limit",
    )
    mode.add_argument(
        "--direct",
        choices=("padded", "plain"),
        help="Discourage measurement recitation with zero-padded or plain signed speed",
    )
    mode.add_argument(
        "--decision-history",
        choices=("with", "without"),
        help="Use the driving decision prompt and plain speed, retaining or dropping prior responses",
    )
    parser.set_defaults(prompt_file="prediction_first.txt")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    evaluate(
        args.source,
        args.stage,
        args.run_id,
        args.port,
        args.smoke,
        args.clip,
        "driving_prediction.txt" if args.max_tokens is not None else args.prompt_file,
        args.max_tokens,
        args.direct,
        args.decision_history,
    )


if __name__ == "__main__":
    main()
