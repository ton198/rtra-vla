"""Record shared CARLA demonstrations and match expert controls after each decision.

The base planner records state and supervision independently of the camera policy.
Training and held-out evaluation each have an explicit set of allowed scenes.
Fixed-command recordings use the same camera replay after their own validation.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from rtra_vla.data.schema import Action
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import lines, read
from rtra_vla.planner.controls import Controller
from rtra_vla.planner.course import Exercise, drive, summary
from rtra_vla.rl.curriculum import Course
from rtra_vla.sft.evaluation import action_metrics
from rtra_vla.sim.carla_world import CarlaWorld
from rtra_vla.sim.interface import Observation

from .policy import Camera, Decision, Driver
from .training import Sample, moving_brake

logger = logging.getLogger(__name__)


class Recorder:
    """Record lossless front views while deferring every command to the expert."""

    def __init__(self) -> None:
        """Begin with an empty episode."""
        self.observations: list[Observation] = []
        self.receipts: list[Action] = []

    def propose(self, obs: Observation) -> None:
        """Record the image before the command is known."""
        if obs.image is None:
            raise ValueError("A rendered observation is required")
        self.observations.append(obs)

    def confirm(self, executed: Action) -> None:
        """Keep receipts for a frame-alignment check."""
        self.receipts.append(executed)


@dataclass(frozen=True)
class Circuit:
    """Shared simulator and expert, with course-specific rollout rules."""

    world: CarlaWorld
    teacher: Controller
    course: Course
    exercises: list[Exercise]

    def demonstrate(self, scenes: list[int], destination: Path) -> dict:
        """Drive the expert once on each reset and pin exact RGB and label bytes."""
        manifest = {}
        records = []
        for item in self.exercises:
            for scene in scenes:
                key = f"{scene}-{item.case.name}"
                recording = Recorder()
                row = drive(
                    self.world,
                    self.teacher,
                    scene,
                    item.case,
                    self.course,
                    destination,
                    item.lesson,
                    driver=recording,
                )
                labels = destination / f"{key}.jsonl"
                rgb = destination / f"{key}.npy"
                for obs, executed, tick in zip(
                    recording.observations,
                    recording.receipts,
                    read(labels),
                    strict=True,
                ):
                    if (
                        tick["frame"] != obs.frame
                        or list(executed) != tick["executed"]
                        or tick["speed_mps"] != obs.speed_mps
                    ):
                        raise RuntimeError(
                            f"Misaligned demonstration at {labels}, frame {obs.frame}"
                        )
                np.save(
                    rgb,
                    np.stack([np.asarray(obs.image) for obs in recording.observations]),
                    allow_pickle=False,
                )
                manifest[key] = {
                    "rgb": sha256(rgb),
                    "labels": sha256(labels),
                    "steps": row["steps"],
                }
                records.append(row)
                logger.info(
                    "Expert %s steps=%d ok=%s", key, row["steps"], row["success"]
                )
        return {"files": manifest, "results": summary(records, self.course)}


def _trace(
    camera: Camera, history: list[Decision], ticks: list[dict], path: Path
) -> list[Sample]:
    """Pair labels with verified receipts. Each recording source checks who commanded them."""
    records = []
    samples = []
    for i, (d, tick) in enumerate(zip(history, ticks, strict=True)):
        obs = d.window
        if (
            d.frame != tick["frame"]
            or obs.speeds[-1] != tick["speed_mps"]
            or tick["next_frame"] != d.frame + 1
            or (i and ticks[i - 1]["next_frame"] != d.frame)
            or not torch.equal(
                obs.actions[-1], torch.tensor(tick["executed"], dtype=torch.float32)
            )
        ):
            raise ValueError(f"Misaligned trajectory at {path} step {i}")
        tokens = obs.decisions[-1].tolist()
        records.append(
            {
                "frame": d.frame,
                "tokens": tokens,
                "text": camera.collate.processor.tokenizer.decode(tokens),
                "student": d.proposal,
                "request": d.request,
                "history": len(obs.images),
                **({"omitted_replies": d.omitted_replies} if d.omitted_replies else {}),
            }
        )
        samples.append(Sample(path.stem, d, tuple(tick["teacher"])))
    lines(path, records)
    return samples


@dataclass(frozen=True)
class Recording:
    """One aligned clip with uint8 CPU RGB [time,height,width,3] and CARLA ticks."""

    name: str
    ticks: list[dict]
    rgb: np.ndarray


def read_recording(
    source: Path, name: str, manifest: dict, size: tuple[int, int]
) -> Recording:
    """Verify the file hashes and dimensions before a source-specific command check."""
    record = manifest[name]
    rgb = source / f"{name}.npy"
    labels = source / f"{name}.jsonl"
    if sha256(rgb) != record["rgb"] or sha256(labels) != record["labels"]:
        raise ValueError(f"Demonstration file changed at {source}/{name}")
    ticks = read(labels)
    pixels = np.load(rgb, allow_pickle=False, mmap_mode="r")
    if (
        not ticks
        or len(ticks) != record["steps"]
        or pixels.shape != (len(ticks), size[1], size[0], 3)
        or pixels.dtype != np.uint8
    ):
        raise ValueError(f"Invalid trajectory at {source}/{name}")
    return Recording(name, ticks, pixels)


def read_demonstration(
    source: Path, name: str, manifest: dict, size: tuple[int, int]
) -> Recording:
    """Require a verified recording with uninterrupted expert actions."""
    clip = read_recording(source, name, manifest, size)
    if any(
        not t["teacher_controlled"] or t["command"] != t["teacher"] for t in clip.ticks
    ):
        raise ValueError(f"Unexpected command in demonstration {clip.name}")
    return clip


def replay_recordings(
    camera: Camera, recordings: list[Recording], destination: Path
) -> list[Sample]:
    """Replay validated clips in parallel, writing only actual receipts after each decision."""
    histories: list[list[Decision]] = [[] for _ in recordings]
    for t in range(max(len(r.ticks) for r in recordings)):
        active = [i for i, r in enumerate(recordings) if t < len(r.ticks)]
        observations = []
        for i in active:
            clip = recordings[i]
            row = clip.ticks[t]
            observations.append(
                Observation(
                    Image.fromarray(clip.rgb[t]), row["speed_mps"], row["frame"]
                )
            )
        decisions = camera.decide([histories[i] for i in active], observations)
        for i, current in zip(active, decisions, strict=True):
            current.window.actions[-1] = torch.tensor(
                recordings[i].ticks[t]["executed"]
            )
            histories[i].append(current)
    result = []
    for clip, history in zip(recordings, histories, strict=True):
        result.extend(
            _trace(camera, history, clip.ticks, destination / f"{clip.name}.jsonl")
        )
    return result


def replay_demonstrations(
    camera: Camera,
    demonstrations: Path,
    split: str,
    scenes: list[int],
    exercises: list[Exercise],
    destination: Path,
) -> list[Sample]:
    """Generate each new token on the shared RGB stream with confirmed teacher history."""
    manifest = json.loads((demonstrations / "summary" / "metrics.json").read_text())[
        split
    ]["files"]
    names = [f"{scene}-{item.case.name}" for item in exercises for scene in scenes]
    if len(names) != len(set(names)) or set(names) != manifest.keys():
        raise ValueError(f"Expect the exact {split} scene set")
    source = demonstrations / "artifacts" / split
    destination.mkdir(parents=True)
    result = []
    for item in exercises:
        names = [f"{scene}-{item.case.name}" for scene in scenes]
        clips = [
            read_demonstration(source, key, manifest, camera.collate.size)
            for key in names
        ]
        result.extend(replay_recordings(camera, clips, destination))
        logger.info("Replay %s %s cumulative=%d", split, item.case.name, len(result))
    return result


def compare(data: list[Sample]) -> dict:
    """Score deterministic proposals against the teacher on these particular states."""
    actions = torch.tensor([s.decision.proposal for s in data])
    targets = torch.tensor([s.teacher for s in data])
    metrics = action_metrics(actions, targets, [s.clip for s in data])
    requested = torch.tensor([s.decision.request for s in data])
    if not torch.equal(actions, requested):
        metrics["requested"] = action_metrics(
            requested, targets, [s.clip for s in data]
        )
    braking = [s for s in data if moving_brake(s)]
    metrics["moving_brake"] = {
        "frames": len(braking),
        "net_brake": sum(
            s.decision.proposal[2] > s.decision.proposal[1] for s in braking
        ),
    }
    histories = [s.decision.window for s in data if len(s.decision.window.images) > 1]
    repeat = sum(torch.equal(w.decisions[-1], w.decisions[-2]) for w in histories)
    metrics.update(
        {
            "repeated": repeat,
            "with_history": len(histories),
            "dual_pedal_over_005": int(
                ((actions[:, 1] > 0.05) & (actions[:, 2] > 0.05)).sum()
            ),
        }
    )
    return metrics


def collect(
    circuit: Circuit,
    camera: Camera,
    scenes: list[int],
    destination: Path,
    *,
    probability: float,
    rng: np.random.Generator,
) -> tuple[dict, list[Sample]]:
    """Drive live camera episodes. A zero teacher probability never overrides the student."""
    if not 0 <= probability <= 1:
        raise ValueError("Invalid intervention probability")
    scores = {}
    samples = []
    for item in circuit.exercises:
        records = []
        for scene in scenes:
            case = item.case
            key = f"{scene}-{case.name}"
            mask = (rng.random(case.ticks) < probability).tolist()
            driver = Driver(camera, mask)
            row = drive(
                circuit.world,
                circuit.teacher,
                scene,
                case,
                circuit.course,
                destination,
                item.lesson,
                driver=driver,
            )
            ticks = read(destination / f"{key}.jsonl")
            if [t["teacher_controlled"] for t in ticks] != mask[
                : len(ticks)
            ] or driver.pending is not None:
                raise RuntimeError(f"Unexpected takeover or missing receipt at {key}")
            for d, tick in zip(driver.history, ticks, strict=True):
                expected = (
                    tick["teacher"] if tick["teacher_controlled"] else list(d.request)
                )
                if expected != tick["command"]:
                    raise ValueError(f"Unexpected command in {key} at frame {d.frame}")
            samples.extend(
                _trace(
                    camera, driver.history, ticks, destination / f"{key}-student.jsonl"
                )
            )
            records.append(row)
            np.save(
                destination / f"{key}.npy",
                np.stack([np.asarray(d.window.images[-1]) for d in driver.history]),
                allow_pickle=False,
            )
            logger.info(
                "%s %s steps=%d teacher=%d success=%s collision=%s offroad=%s final=%.3f gap=%s",
                destination.name,
                key,
                row["steps"],
                row["teacher_ticks"],
                row["success"],
                row["collision"],
                row["offroad"],
                row["final_speed_mps"],
                None if row["final_gap_m"] is None else round(row["final_gap_m"], 2),
            )
        scores[case.name] = summary(records, circuit.course)
    return scores, samples


def autonomous(
    room: Circuit, camera: Camera, scenes: list[int], output: Path, seed: int
) -> dict:
    """Keep expert labels for comparison, never feeding them to the acting policy."""
    results, samples = collect(
        room, camera, scenes, output, probability=0.0, rng=np.random.default_rng(seed)
    )
    if any(
        row["teacher_ticks"] for group in results.values() for row in group["records"]
    ):
        raise RuntimeError("Teacher intervention in autonomous evaluation")
    return {"results": results, "actions": compare(samples)}
