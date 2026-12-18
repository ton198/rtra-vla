"""Adapt a frozen autoregressive driving policy with an exclusive residual action head.

The head sees two front camera crops, the current post-reasoning hidden state,
the original policy proposal, speed history and actuator receipts. Ground-truth
road alignment and other actors enter only the learning target.
"""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F

from rtra_vla.data.schema import Action
from rtra_vla.planner.controls import pedals
from rtra_vla.rl.online import Readout, frame_window, greedy_readout
from rtra_vla.sft.model import DrivingModel
from rtra_vla.sft.windows import Collator, Window
from rtra_vla.sim.interface import Observation


@dataclass(frozen=True)
class Features:
    """One unbatched CPU example or a stacked batch with the same trailing dimensions."""

    crops: Tensor  # uint8 [...,6,64,160]
    hidden: Tensor  # bfloat16 [...,D]
    state: Tensor  # float32 [...,10]

    @classmethod
    def stack(cls, items: list["Features"], device: torch.device) -> "Features":
        """Copy a group of examples onto the action head's device."""
        return cls(
            *(
                torch.stack([getattr(e, name) for e in items]).to(device)
                for name in ("crops", "hidden", "state")
            )
        )


def _crop(image: Image.Image) -> Tensor:
    """Retain the road and horizon in a 160 by 64 RGB patch."""
    pixels = np.asarray(
        image.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
    )[24:88]
    return torch.from_numpy(pixels.copy()).permute(2, 0, 1)


def features(window: Window, readout: Readout) -> Features:
    """Read current RGB and hK while excluding reserved current actions and token slots."""
    speeds = window.speeds
    now = speeds[-1]
    previous = speeds[-2] if len(speeds) > 1 else now
    past = max(0, len(speeds) - 4)
    receipt = window.actions[-2] if len(speeds) > 1 else torch.zeros(4)
    state = torch.tensor(
        [
            now / 5,
            (now - previous) / 0.8,
            (now - speeds[past]) / 2,
            float(receipt[0]),
            float(receipt[1] - receipt[2]),
            float(len(speeds) > 1),
            *readout.action,
        ],
        dtype=torch.float32,
    )
    crops = torch.cat([_crop(window.images[-1]), _crop(window.images[past])])
    return Features(crops, readout.hidden, state)


def supervision(entry: dict) -> Tensor:
    """Build targets for the teacher controls and auxiliary distance and pose estimates."""
    steer, gas, brake, reverse = entry["teacher"]
    if reverse or gas * brake:
        raise ValueError("Expected an exclusive forward teacher")
    target = entry["target"]
    leader = target["gap"] < 50
    alignment = entry["alignment"]
    return torch.tensor(
        [
            steer,
            gas - brake,
            float(leader),
            7 / (5 + max(0, target["gap"])) if leader else 0,
            target["lead_speed"] / 5,
            alignment["right_m"],
            alignment["heading"] * 5,
        ],
        dtype=torch.float32,
    )


class ActionAdapter(nn.Module):
    """Train steering and signed pedal corrections, regularized by scene prediction."""

    def __init__(self, width: int) -> None:
        """Initialize both physical corrections to zero for exact forward-policy warmup."""
        super().__init__()
        self.rgb = nn.Sequential(
            nn.Conv2d(6, 24, 5, stride=2, padding=2),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 10, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.language = nn.Sequential(
            nn.LayerNorm(width, elementwise_affine=False),
            nn.Dropout(0.1),
            nn.Linear(width, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.motion = nn.Sequential(
            nn.Linear(10, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU()
        )
        self.fuse = nn.Sequential(
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU()
        )
        self.action = nn.Linear(64 + 10, 2)
        self.estimates = nn.Linear(64, 5)
        nn.init.zeros_(self.action.weight)
        nn.init.zeros_(self.action.bias)

    def forward(self, x: Features) -> Tensor:
        """Return [B,7] with bounded steering and effort, presence logit and four auxiliaries."""
        image = x.crops.float() / 127.5 - 1
        fused = self.fuse(
            torch.cat(
                [
                    self.rgb(image),
                    self.language(x.hidden.float()),
                    self.motion(x.state),
                ],
                1,
            )
        )
        proposal = torch.stack([x.state[:, 6], x.state[:, 7] - x.state[:, 8]], 1)
        delta = self.action(torch.cat([fused, x.state], 1))
        action = (proposal.clip(-0.98, 0.98).atanh() + delta).tanh()
        return torch.cat([action, self.estimates(fused)], 1)


def loss(pred: Tensor, truth: Tensor) -> Tensor:
    """Penalize executed command error with auxiliary supervision for rare corrections."""
    error = (pred - truth).square()
    control = 4 * error[:, 0] + error[:, 1]
    presence = F.binary_cross_entropy_with_logits(pred[:, 2], truth[:, 2])
    return control.mean() + 0.10 * presence + 0.4 * error[:, 3:].mean()


class LearnerDriver:
    """One fresh on-policy sliding window with optional, pre-sampled teacher decisions."""

    def __init__(
        self,
        model: DrivingModel,
        collate: Collator,
        frames: int,
        student: ActionAdapter,
        demonstrate: list[bool],
    ) -> None:
        """Allocate independent episode history. Evaluation supplies only false mask values."""
        self.model = model
        self.collate = collate
        self.frames = frames
        self.student = student.eval()
        self.demonstrate = demonstrate
        self.history: list[Window] = []
        self.inputs: list[Features] = []
        self.predictions: list[list[float]] = []
        self.pending = False

    @torch.no_grad()
    def propose(self, obs: Observation) -> Action | None:
        """Generate ten native tokens followed by a camera-only physical proposal."""
        if self.pending:
            raise RuntimeError("Missing CARLA receipt")
        window = frame_window("camera", self.history, obs, self.frames)
        state = greedy_readout(self.model, self.collate, window)
        sample = features(window, state)
        batch = Features.stack([sample], next(self.student.parameters()).device)
        pred = self.student(batch)[0].tolist()
        window.decisions[-1] = state.tokens
        self.history.append(window)
        self.inputs.append(sample)
        self.predictions.append(pred)
        self.pending = True
        if self.demonstrate[len(self.inputs) - 1]:
            return None
        return pedals(pred[0], pred[1])

    def confirm(self, executed: Action) -> None:
        """Commit what CARLA applied, including any demonstration action during training."""
        if not self.pending:
            raise RuntimeError("No pending decision")
        self.history[-1].actions[-1] = torch.tensor(executed)
        self.pending = False
