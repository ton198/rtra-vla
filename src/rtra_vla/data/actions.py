"""Decode same-frame Bench2DriveZoo tools/gen_tcp_data.py TCP indices in project order."""

import math
from numbers import Real

from .schema import Action

TCP_COMMIT = "8a08b07883f10b7d83f6bf5dd475bda91a91c50a"
_STEERING = (-0.5, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5)
_ACTIONS = (
    (0.0, 0.0, 1.0, 0.0),
    *((s, 0.7, 0.0, 0.0) for s in _STEERING),
    *((s, 0.3, 0.0, 0.0) for s in (-0.7, *_STEERING, 0.7)),
    *((s, 0.0, 0.0, 0.0) for s in (-1.0, -0.6, -0.3, -0.1)),
    (0.0, 1.0, 0.0, 0.0),
    *((s, 0.0, 0.0, 0.0) for s in (0.1, 0.3, 0.6, 1.0)),
    *((s, 0.5, 0.0, 1.0) for s in _STEERING),
)


def decode(index: Real) -> Action:
    """Return (steer, throttle, brake, reverse) for the same-frame TCP command."""
    if (
        isinstance(index, bool)
        or not isinstance(index, Real)
        or not math.isfinite(index)
        or index != int(index)
    ):
        raise ValueError(f"Invalid TCP index {index!r}")
    if not 0 <= index < len(_ACTIONS):
        raise ValueError(f"Unknown TCP index {index!r}")
    return _ACTIONS[int(index)]
