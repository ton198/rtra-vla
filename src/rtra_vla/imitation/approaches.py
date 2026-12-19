"""Record and replay real CARLA approaches under identical executed commands.

An existing training trajectory supplies only the control sequence for a second
reset. The alternate parked-car distance changes all camera frames and expert
labels. Nothing uses a swapped image, synthetic speed or a held-out trajectory.
"""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from rtra_vla.data.schema import Action
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import read
from rtra_vla.planner.course import Exercise, drive
from rtra_vla.sim.interface import Observation

from .episodes import (
    Circuit,
    Recording,
    read_recording,
    replay_demonstrations,
    replay_recordings,
)
from .pedals import brake_contrast, effort
from .policy import Camera
from .training import Sample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Approach:
    """Two resets of one road, with commands from the first used in the second."""

    original: Exercise
    alternate: Exercise
    ticks: int
    original_is_far: bool

    @property
    def name(self) -> str:
        """Name both the command source and the actual parked-car task."""
        return f"{self.original.case.name}-at-{self.alternate.case.name}"


def approaches(exercises: list[Exercise]) -> list[Approach]:
    """Use the two final lessons and the clear-lane horizon for a collision-free prefix."""
    basic = [item for item in exercises if item.lesson is not None]
    if len(basic) < 2:
        raise ValueError("Two distinct lessons are required for paired approaches")
    far, near = basic[-2:]
    horizon = basic[0].case.ticks
    if min(far.case.ticks, near.case.ticks) < horizon:
        raise ValueError("Expected enough commands in both trajectories")
    return [Approach(far, near, horizon, True), Approach(near, far, horizon, False)]


class CommandReplay:
    """Execute recorded controls. The live expert independently observes and labels each tick."""

    def __init__(self, ticks: list[dict]) -> None:
        """Keep the original prefix and collect RGB from a fresh simulation."""
        self.ticks = ticks
        self.images: list[np.ndarray] = []
        self._pending: list[float] | None = None

    def propose(self, obs: Observation) -> Action:
        """Use only the original command at this time index and record the actual view."""
        if self._pending is not None:
            raise RuntimeError("Expected a CARLA receipt before the next observation")
        if obs.image is None or len(self.images) >= len(self.ticks):
            raise ValueError("Missing image or truncated control source")
        tick = self.ticks[len(self.images)]
        self.images.append(np.asarray(obs.image))
        self._pending = tick["executed"]
        return tuple(tick["command"])

    def confirm(self, executed: Action) -> None:
        """Reject a mismatch in what CARLA actually applied to the vehicle."""
        if self._pending is None:
            raise RuntimeError("No pending replay command")
        if list(executed) != self._pending:
            raise ValueError("Different CARLA receipts under the same recorded command")
        self._pending = None


def check_prefix(first: list[dict], second: list[dict], approach: Approach) -> float:
    """Verify control identity, ego dynamics and ordering of leader gaps on each tick."""
    if len(second) != approach.ticks or len(first) < approach.ticks:
        raise ValueError("Incomplete control pair")
    error = 0.0
    for i, (a, b) in enumerate(zip(first[: approach.ticks], second, strict=True)):
        far, near = (a, b) if approach.original_is_far else (b, a)
        if (
            not a["teacher_controlled"]
            or b["teacher_controlled"]
            or a["teacher"] != a["command"]
            or a["command"] != b["command"]
            or a["executed"] != b["executed"]
            or not far["target"]["gap"] > near["target"]["gap"]
            or any(
                r["collision"] or r["offroad"] or r["frame"] + 1 != r["next_frame"]
                for r in (a, b)
            )
            or (
                i
                and (
                    first[i - 1]["next_frame"] != a["frame"]
                    or second[i - 1]["next_frame"] != b["frame"]
                )
            )
        ):
            raise ValueError(f"Invalid control pair {approach.name} at tick {i}")
        for field in ("speed_mps", "next_speed_mps", "offset_m", "progress_m"):
            difference = abs(a[field] - b[field])
            if not difference <= 0.001:
                raise ValueError(f"{field} mismatch for {approach.name} at tick {i}")
            error = max(error, difference)
    return error


def record_approaches(
    room: Circuit, scenes: list[int], demos: Path, output: Path
) -> dict:
    """Render both alternative trajectories per training scene and seal exact RGB and labels."""
    manifest = json.loads((demos / "summary/metrics.json").read_text())["train"][
        "files"
    ]
    output.mkdir()
    files = {}
    for approach in approaches(room.exercises):
        case = replace(
            approach.alternate.case, name=approach.name, ticks=approach.ticks
        )
        for scene in scenes:
            key = f"{scene}-{approach.original.case.name}"
            path = demos / "artifacts/train" / f"{key}.jsonl"
            if sha256(path) != manifest[key]["labels"]:
                raise ValueError(f"Changed control source {path}")
            original = read(path)
            replay = CommandReplay(original[: approach.ticks])
            # The shortened drive supplies state labels only. No course score is used.
            drive(
                room.world,
                room.teacher,
                scene,
                case,
                room.course,
                output,
                approach.alternate.lesson,
                driver=replay,
            )
            name = f"{scene}-{case.name}"
            labels = output / f"{name}.jsonl"
            error = check_prefix(original, read(labels), approach)
            rgb = output / f"{name}.npy"
            np.save(rgb, np.stack(replay.images), allow_pickle=False)
            files[name] = {
                "source": key,
                "steps": approach.ticks,
                "labels": sha256(labels),
                "rgb": sha256(rgb),
                "max_ego_difference": error,
            }
            logger.info(
                "Verified %s against %s, max ego deviation %.6g", name, key, error
            )
    return files


def _score(pairs: list[tuple[Sample, Sample]]) -> dict:
    """Compare far minus near under identical controls, treating recording order symmetrically."""
    if not pairs:
        return {"pairs": 0}
    labels = [effort(a.teacher) - effort(b.teacher) for a, b in pairs]
    estimates = [
        effort(a.decision.proposal) - effort(b.decision.proposal) for a, b in pairs
    ]
    return {
        "pairs": len(pairs),
        "teacher_difference": mean(labels),
        "student_difference": mean(estimates),
        "absolute_error": mean(
            abs(x - y) for x, y in zip(labels, estimates, strict=True)
        ),
        "positive_difference": sum(x > 0 for x in estimates),
        "changed_text": sum(
            not torch.equal(
                a.decision.window.decisions[-1], b.decision.window.decisions[-1]
            )
            for a, b in pairs
        ),
    }


@dataclass(frozen=True)
class PairedReplay:
    """Additional drives in original/alternate order for sampling, plus far/near statistics."""

    examples: list[tuple[Sample, Sample]]
    scores: dict


def _match_recording(
    originals: list[Sample], clip: Recording, ticks: int
) -> list[Sample]:
    """Check the command, actual receipt and speed again when consuming a sealed drive."""
    prefix = originals[:ticks]
    if len(prefix) != ticks or len(clip.ticks) != ticks:
        raise ValueError(f"Different source prefix length for {clip.name}")
    for sample, tick in zip(prefix, clip.ticks, strict=True):
        window = sample.decision.window
        if (
            tick["teacher_controlled"]
            or list(sample.teacher) != tick["command"]
            or not torch.equal(window.actions[-1], torch.tensor(tick["executed"]))
            or not abs(window.speeds[-1] - tick["speed_mps"]) <= 0.001
        ):
            raise ValueError(f"Incorrect replayed controls for {clip.name}")
    return prefix


def paired_replay(
    camera: Camera,
    originals: list[Sample],
    scenes: list[int],
    exercises: list[Exercise],
    source: Path,
    output: Path,
) -> PairedReplay:
    """Recompute both directions on actual command histories with the same frozen camera."""
    files = json.loads((source / "summary/metrics.json").read_text())["files"]
    scenarios = approaches(exercises)
    expected = {
        f"{scene}-{scenario.name}" for scene in scenes for scenario in scenarios
    }
    if set(files) != expected or not expected or len(scenes) != len(set(scenes)):
        raise ValueError("Unexpected matched training road set")
    old = defaultdict(list)
    for sample in originals:
        old[sample.clip].append(sample)
    output.mkdir()
    result = []
    ordered = []
    for scenario in scenarios:
        clips = []
        first = []
        for scene in scenes:
            name = f"{scene}-{scenario.name}"
            clip = read_recording(
                source / "artifacts/approaches", name, files, camera.collate.size
            )
            key = f"{scene}-{scenario.original.case.name}"
            if files[name]["source"] != key:
                raise ValueError(f"Different source prefix for {name}")
            first.extend(_match_recording(old[key], clip, scenario.ticks))
            clips.append(clip)
        second = replay_recordings(camera, clips, output)
        for original, alternate in zip(first, second, strict=True):
            result.append((original, alternate))
            ordered.append(
                (original, alternate)
                if scenario.original_is_far
                else (alternate, original)
            )
    contrast = [(a, b) for a, b in ordered if brake_contrast(a.teacher, b.teacher)]
    return PairedReplay(
        result, {"all": _score(ordered), "brake_contrast": _score(contrast)}
    )


def assess_approaches(
    camera: Camera,
    demos: Path,
    approaches_dir: Path,
    exercises: list[Exercise],
    scenes: list[int],
    output: Path,
) -> dict:
    """Regenerate both real command histories from scratch with the locked student."""
    originals = replay_demonstrations(
        camera, demos, "train", scenes, exercises, output / "paired-original"
    )
    return paired_replay(
        camera,
        originals,
        scenes,
        exercises,
        approaches_dir,
        output / "paired-alternate",
    ).scores
