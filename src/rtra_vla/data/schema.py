"""Frame contracts and run locations. No filesystem changes or decoding here."""

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

RUNS = Path("runs/001-data-pipeline")
ACTION_ORDER = ("steer", "throttle", "brake", "reverse")
Action = tuple[float, float, float, float]  # reverse is exactly 0.0 or 1.0


@dataclass(frozen=True)
class Frame:
    """One aligned observation with unnormalized expert supervision."""

    frame_id: str
    rgb_front: str
    speed_mps: float
    expert_action_index: int
    action: Action


@dataclass(frozen=True)
class Label:
    """One locked text and its standalone Student token IDs."""

    frame_id: str
    decision: str
    decision_ids: list[int]


@dataclass(frozen=True)
class Clip:
    """Ordered frames keyed by original clip name."""

    clip_id: str
    frames: list[Frame]


@dataclass(frozen=True)
class Settings:
    """Validated sampling and submission parameters."""

    sample_hz: int
    batch_size: int
    max_rewrites: int

    def __post_init__(self) -> None:
        """Limit a submission to one contact sheet and enforce the retry ceiling."""
        for key, minimum, limit in (
            ("sample_hz", 1, 1000),
            ("batch_size", 1, 16),
            ("max_rewrites", 0, 3),
        ):
            value = getattr(self, key)
            if type(value) is not int or not minimum <= value <= limit:
                raise ValueError(f"Invalid {key}={value}")


def settings() -> Settings:
    """Load the repository configuration from the project root."""
    with Path("configs/data_pipeline.toml").open("rb") as stream:
        return Settings(**tomllib.load(stream))


def home() -> Path:
    """Default to a sibling of this checkout, independent of the caller's directory."""
    checkout = Path(__file__).resolve().parents[3]
    configured = os.environ.get("RTRA_HOME")
    root = (
        Path(configured).expanduser()
        if configured
        else checkout.parent / "rtra-vla-artifacts"
    ).resolve()
    if root.is_relative_to(checkout):
        raise ValueError("RTRA_HOME must be outside the repository")
    return root


@dataclass(frozen=True)
class Layout:
    """Use a unique run ID as data version to avoid mixing generations."""

    root: Path
    version: str

    def __post_init__(self) -> None:
        """Prevent paths escaping the version directory."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.version):
            raise ValueError(self.version)

    @property
    def run(self) -> Path:
        """Locate logs, summary and task outputs."""
        return self.root / RUNS / self.version

    @property
    def tasks(self) -> Path:
        """Locate independent clip workspaces."""
        return self.run / "artifacts/annotation"

    @property
    def processed(self) -> Path:
        """Locate standardized frames and images."""
        return self.root / "processed/bench2drive" / self.version

    @property
    def dataset(self) -> Path:
        """Locate the published, immutable dataset."""
        return self.root / "datasets/bench2drive" / self.version
