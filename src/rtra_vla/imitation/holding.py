"""Recreate a successful parked-leader trajectory and test for motion after its horizon.

The prefix must match the recorded decisions and vehicle state at every step.
Only after that check does the policy consume fresh images without resetting.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import lines, read
from rtra_vla.sim.curriculum import stable_stop
from rtra_vla.sim.interface import Observation, Simulator, Transition

from .policy import Camera, Decision, Driver


def _verify(decision: Decision, step: Transition, old: dict, proposal: dict) -> float:
    """Require matching causal decisions and return the largest absolute state deviation."""
    if (
        old["teacher_controlled"]
        or old["frame"] != proposal["frame"]
        or old["next_frame"] != old["frame"] + 1
        or decision.window.decisions[-1].tolist() != proposal["tokens"]
        or list(decision.proposal) != proposal["student"]
        or list(decision.request) != old["command"]
        or list(step.executed) != old["executed"]
        or step.done
        or step.clearance_m is None
    ):
        raise ValueError(f"Prefix decision mismatch at source frame {old['frame']}")
    error = max(
        abs(step.observation.speed_mps - old["next_speed_mps"]),
        abs(step.offset_m - old["offset_m"]),
        abs(step.progress_m - old["progress_m"]),
        abs(step.clearance_m - old["clearance_m"]),
    )
    if not error <= 0.001:
        raise ValueError(f"Prefix physics mismatch at source frame {old['frame']}")
    return error


def _act(world: Simulator, driver: Driver, obs: Observation) -> Transition:
    """Apply exactly one student command and append only its confirmed receipt."""
    command = driver.propose(obs)
    if command is None:
        raise RuntimeError("Unexpected intervention in stop extension")
    step = world.step(command)
    driver.confirm(step.executed)
    if step.observation.frame != obs.frame + 1 or step.clearance_m is None:
        raise RuntimeError("Missing leader or skipped live tick")
    return step


def extend_stop(
    world: Simulator,
    camera: Camera,
    scene: int,
    source: Path,
    output: Path,
    horizon: int,
    extra: int,
) -> dict:
    """Replay the prefix on its original observations and continue from the next live frame.

    The caller configures launch speed, stationary lead distance and a fresh output
    directory. Source and output are file stems. Only the continued ticks are new.
    """
    if extra < 1 or horizon < 1 or scene % 2:
        raise ValueError("Expected positive horizons and an even scene")
    rgb = source.with_suffix(".npy")
    ticks = source.with_suffix(".jsonl")
    predictions = source.with_name(source.name + "-student.jsonl")
    images = np.load(rgb, mmap_mode="r", allow_pickle=False)
    rows, proposed = read(ticks), read(predictions)
    width, height = camera.collate.size
    if (
        images.shape != (horizon, height, width, 3)
        or images.dtype != np.uint8
        or len(rows) != horizon
        or len(proposed) != horizon
    ):
        raise ValueError(f"Truncated stop at {source}")
    driver = Driver(camera, [False] * (horizon + extra))
    obs = world.reset(scene + 1)
    deviation = 0.0
    for i, (old, proposal) in enumerate(zip(rows, proposed, strict=True)):
        if abs(obs.speed_mps - old["speed_mps"]) > 0.001 or (
            i and rows[i - 1]["next_frame"] != old["frame"]
        ):
            raise ValueError(f"Unexpected prefix state at {source} step {i}")
        replay = Observation(Image.fromarray(images[i]), old["speed_mps"], obs.frame)
        step = _act(world, driver, replay)
        deviation = max(deviation, _verify(driver.history[-1], step, old, proposal))
        obs = step.observation

    frames = []
    tail = []
    continued = []
    for _ in range(extra):
        frames.append(np.asarray(obs.image))
        step = _act(world, driver, obs)
        continued.append(step)
        last = driver.history[-1]
        ids = last.window.decisions[-1].tolist()
        tail.append(
            {
                "frame": obs.frame,
                "speed_mps": obs.speed_mps,
                "tokens": ids,
                "text": camera.collate.processor.tokenizer.decode(ids),
                "history": len(last.window.images),
                "student": last.proposal,
                "command": last.request,
                "executed": step.executed,
                "next_frame": step.observation.frame,
                "next_speed_mps": step.observation.speed_mps,
                "clearance_m": step.clearance_m,
                "progress_m": step.progress_m,
                "collision": step.collision,
                "offroad": step.offroad,
            }
        )
        obs = step.observation
        if step.done:
            break
    lines(output.with_suffix(".jsonl"), tail)
    np.save(output.with_suffix(".npy"), np.stack(frames), allow_pickle=False)
    low = min(t["clearance_m"] for t in tail)
    high = max(t["clearance_m"] for t in tail)
    peak = max(abs(t["next_speed_mps"]) for t in tail)
    return {
        "scene": scene,
        "source_sha256": {f.name: sha256(f) for f in (ticks, predictions, rgb)},
        "verified_steps": horizon,
        "max_state_difference": deviation,
        "steps": len(tail),
        "start_gap_m": rows[-1]["clearance_m"],
        "min_gap_m": low,
        "max_gap_m": high,
        "peak_speed_mps": peak,
        "final_gap_m": tail[-1]["clearance_m"],
        "progress_m": sum(t["progress_m"] for t in tail),
        "collision": step.collision,
        "offroad": step.offroad,
        "held": len(tail) == extra and stable_stop(continued),
    }
