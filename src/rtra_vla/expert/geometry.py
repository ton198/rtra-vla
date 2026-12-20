"""Project planar CARLA positions onto the locally active polyline, in metres.

The caller chooses the route. Projection never uses future vehicle observations.
"""

import math
from dataclasses import dataclass

import numpy as np

from .controls import Alignment


@dataclass(frozen=True)
class Projection:
    """Progress from the start and signed displacement right of the reference."""

    along: float
    lateral: float
    yaw: float


class Route:
    """A nondegenerate XY polyline parameterized by actual arc length."""

    def __init__(self, points: np.ndarray) -> None:
        """Copy an [N,2] XY array and remove adjacent duplicate positions."""
        xy = np.asarray(points, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
            raise ValueError("Route needs at least two finite XY points")
        self.xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-5]]
        if len(self.xy) < 2:
            raise ValueError("Zero length route")
        edge = np.diff(self.xy, axis=0)
        self.lengths = np.linalg.norm(edge, axis=1)
        self.tangent = edge / self.lengths[:, None]
        self.dist = np.r_[0, np.cumsum(self.lengths)]
        self.length = float(self.dist[-1])

    def point(self, s: np.ndarray | float) -> np.ndarray:
        """Return an XY point per distance and extrapolate at both endpoints."""
        i = (np.searchsorted(self.dist, s, side="right") - 1).clip(
            0, len(self.lengths) - 1
        )
        return self.xy[i] + self.tangent[i] * (np.asarray(s) - self.dist[i])[..., None]

    def project(
        self, xy: np.ndarray, start: float = 0, end: float = math.inf
    ) -> Projection:
        """Use the closest point on segments overlapping the local search interval."""
        lo = max(0, min(len(self.lengths) - 1, int(self.dist.searchsorted(start)) - 1))
        hi = min(
            len(self.lengths),
            max(lo + 1, int(self.dist.searchsorted(end, side="right"))),
        )
        delta = xy - self.xy[lo:hi]
        t = self.tangent[lo:hi]
        s = np.einsum("ij,ij->i", delta, t).clip(0, self.lengths[lo:hi])
        error = delta - t * s[:, None]
        j = np.einsum("ij,ij->i", error, error).argmin()
        side = t[j, 0] * error[j, 1] - t[j, 1] * error[j, 0]
        return Projection(
            float(self.dist[lo + j] + s[j]), float(side), math.atan2(t[j, 1], t[j, 0])
        )

    def alignment(self, pose: Projection, yaw: float, speed: float) -> Alignment:
        """Use a local two-sided heading and short forward curvature preview in radians."""
        length = min(6.0, 2.0 + 0.3 * speed)
        a, b, c = self.point(pose.along + np.array([-1.0, 1.0, length + 1]))
        heading = math.atan2(b[1] - a[1], b[0] - a[0])
        ahead = math.atan2(c[1] - b[1], c[0] - b[0])
        curvature = math.remainder(ahead - heading, math.tau) / (1 + 0.5 * length)
        return Alignment(
            -pose.lateral, math.remainder(heading - yaw, math.tau), curvature
        )
