"""Compare lexical cues in two aligned four-channel Mini releases.

Counts are per frame, or per adjacent pair within a clip. They help select
examples for visual review and never determine label acceptance.
"""

import argparse
import json
import re
from collections import Counter
from itertools import pairwise

from rtra_vla.data.schema import ACTION_ORDER, Layout, home
from rtra_vla.data.sources import inventory
from rtra_vla.data.storage import read

REVERSE = re.compile(r"\breverse\b", re.IGNORECASE)
BRAKE = re.compile(r"\bbrak(?:e|es|ed|ing)\b", re.IGNORECASE)
CONTROL = re.compile(
    r"\b(?:steer(?:s|ed|ing)?|throttle|reverse|gear|pedal)\b", re.IGNORECASE
)
MODAL = re.compile(
    r"\b(?:may|might|could|unclear|uncertain|perhaps|possibly)\b", re.IGNORECASE
)


def count_cues(frames: list[dict]) -> Counter[str]:
    """Count word matches once per frame, retaining unmatched action denominators."""
    counts = Counter(frames=len(frames), adjacent_pairs=len(frames) - 1)
    for frame in frames:
        text = frame["decision"]
        brake, reverse = frame["action"][2:]
        for name, active, pattern in (
            ("brake", brake, BRAKE),
            ("reverse", reverse, REVERSE),
        ):
            group = f"{name}_{'on' if active else 'off'}"
            counts[group] += 1
            counts[group + "_mentions"] += int(bool(pattern.search(text)))
        counts["control_terms"] += int(bool(CONTROL.search(text)))
        counts["uncertainty_terms"] += int(bool(MODAL.search(text)))
    for a, b in pairwise(frames):
        first, second = a["decision"], b["decision"]
        counts["equal_neighbors"] += int(first == second)
        counts["lowercase_continuations"] += int(
            first[-1] not in ".!?" and second[0].islower()
        )
    return counts


def compare(baseline: list[dict], candidate: list[dict]) -> dict:
    """Require the same ordered Mini observations and controls before pooling."""
    result = {}
    totals = {"baseline": Counter(), "candidate": Counter()}
    for name, old, new in zip(inventory(), baseline, candidate, strict=True):
        if old["clip_id"] != name or new["clip_id"] != name:
            raise ValueError(f"Expected aligned clips at {name}")
        if not old["frames"]:
            raise ValueError(f"Empty clip {name}")
        for i, (a, b) in enumerate(zip(old["frames"], new["frames"], strict=True)):
            if (
                a["frame_id"] != f"{i:05d}"
                or len(a["action"]) != len(ACTION_ORDER)
                or a | {"decision": b["decision"], "decision_ids": b["decision_ids"]}
                != b
            ):
                raise ValueError(f"Inputs differ at {name} {i:05d}")
        result[name] = {}
        for label, clip in (("baseline", old), ("candidate", new)):
            counts = count_cues(clip["frames"])
            result[name][label] = counts
            totals[label].update(counts)
    return {"total": totals, "clips": result}


def main() -> None:
    """Print JSON for two verified releases with identical image and tokenizer pins."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    old = Layout(home(), args.baseline).dataset
    new = Layout(home(), args.candidate).dataset
    for name, a, b in zip(
        inventory(),
        read(old / "manifest.jsonl"),
        read(new / "manifest.jsonl"),
        strict=True,
    ):
        if (
            a["clip_id"] != name
            or b["clip_id"] != name
            or a["status"] != "accepted"
            or b["status"] != "accepted"
            or a["action_order"] != list(ACTION_ORDER)
            or b["action_order"] != list(ACTION_ORDER)
            or a["tokenizer"] != b["tokenizer"]
            or a["image_sha256"] != b["image_sha256"]
        ):
            raise ValueError(f"Release metadata differs at {name}")
    comparison = compare(read(old / "accepted.jsonl"), read(new / "accepted.jsonl"))
    print(json.dumps(vars(args) | comparison, indent=2))


if __name__ == "__main__":
    main()
