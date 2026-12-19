"""Measure immediate visual sensitivity on pairs of recorded CARLA drives.

Only the current image crosses clips. History, speed and executed controls stay
on the original trajectory. The new decisions are never fed back or scored as
if the expert had visited those hybrid states.
"""

from collections import defaultdict
from pathlib import Path
from statistics import mean

from rtra_vla.data.schema import Action
from rtra_vla.data.storage import lines
from rtra_vla.sim.interface import Observation

from .policy import Camera, Decision
from .training import Sample


def _effort(action: Action) -> float:
    """Report throttle minus brake for comparison, with no actuator mapping."""
    return action[1] - action[2]


def _tokens(d: Decision) -> list[int]:
    """Use the ten current generated IDs, excluding past text and action slots."""
    return d.window.decisions[-1].tolist()


def _cross(
    camera: Camera, originals: list[list[Sample]], donors: list[list[Sample]], step: int
) -> list[Decision]:
    """Rebuild a batch of unchanged expert prefixes, changing only the last RGB."""
    histories = [[s.decision for s in clip[:step]] for clip in originals]
    observations = []
    for source, donor in zip(originals, donors, strict=True):
        d = source[step].decision
        image = donor[step].decision.window.images[-1]
        observations.append(Observation(image, d.window.speeds[-1], d.frame))
    return camera.decide(histories, observations)


def _pair(
    scene: int,
    step: int,
    far: Sample,
    near: Sample,
    closer: Decision,
    farther: Decision,
) -> dict:
    """Compute a far-minus-near difference on each fixed history, then average them."""
    f, n = far.decision, near.decision
    if step == 0 and f.window.speeds[-1] == n.window.speeds[-1]:
        for actual, expected in ((closer, n), (farther, f)):
            if actual.proposal != expected.proposal or _tokens(actual) != _tokens(
                expected
            ):
                raise RuntimeError("First frame must reproduce the other clip")
    a = _effort(f.proposal) - _effort(closer.proposal)
    b = _effort(farther.proposal) - _effort(n.proposal)
    return {
        "scene": scene,
        "step": step,
        "far_frame": f.frame,
        "near_frame": n.frame,
        "far_history_near_image": {
            "tokens": _tokens(closer),
            "student": closer.proposal,
        },
        "near_history_far_image": {
            "tokens": _tokens(farther),
            "student": farther.proposal,
        },
        "brake_contrast": near.teacher[2] >= 0.1 > far.teacher[2],
        "teacher_difference": _effort(far.teacher) - _effort(near.teacher),
        "student_difference": _effort(f.proposal) - _effort(n.proposal),
        "image_difference": (a + b) / 2,
        "changed_text": int(_tokens(f) != _tokens(closer))
        + int(_tokens(n) != _tokens(farther)),
    }


def _summary(records: list[dict]) -> dict:
    """Return frame-pair means or a missing result when no teacher contrast occurs."""
    return {
        "pairs": len(records),
        "changed_text": sum(r["changed_text"] for r in records),
        **{
            key: mean(r[key] for r in records) if records else None
            for key in ("teacher_difference", "student_difference", "image_difference")
        },
    }


def compare_views(
    camera: Camera,
    samples: list[Sample],
    scenes: list[int],
    far_case: str,
    near_case: str,
    output: Path,
) -> dict:
    """Swap current RGB in both directions at every paired tick without advancing CARLA.

    Input samples come from full replay in chronological order within each clip.
    Use the original batch order to preserve the numerical path of the frozen VLM.
    """
    clips: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        clips[sample.clip].append(sample)
    far = [clips[f"{scene}-{far_case}"] for scene in scenes]
    near = [clips[f"{scene}-{near_case}"] for scene in scenes]
    lengths = {len(clip) for clip in far + near}
    if (
        far_case == near_case
        or len(lengths) != 1
        or 0 in lengths
        or len(set(scenes)) != len(scenes)
    ):
        raise ValueError("Expected one complete, equal-length pair per road")
    records = []
    for i in range(len(far[0])):
        closer = _cross(camera, far, near, i)
        farther = _cross(camera, near, far, i)
        for scene, f, n, a, b in zip(scenes, far, near, closer, farther, strict=True):
            records.append(_pair(scene, i, f[i], n[i], a, b))
    lines(output, records)
    return {
        "far": far_case,
        "near": near_case,
        "all": _summary(records),
        "brake_contrast": _summary([r for r in records if r["brake_contrast"]]),
    }
