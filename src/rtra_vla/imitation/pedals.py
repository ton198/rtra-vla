"""Compare paired pedal decisions during training and action diagnostics.

Pairs use adjacent samples only during fitting. Scoring takes two named actions
from matching points in different drives. These helpers never alter the controls.
"""

from torch import Tensor

from rtra_vla.data.schema import Action
from rtra_vla.sft.model import normalized


def effort(action: Action) -> float:
    """Return throttle minus brake as a signed measurement without actuator changes."""
    return action[1] - action[2]


def brake_contrast(far: Action, near: Action) -> bool:
    """Mark ticks when only the closer lead prompts substantial expert braking."""
    return near[2] >= 0.1 > far[2]


def pedal_difference_loss(raw: Tensor, targets: Tensor) -> Tensor:
    """Match normalized throttle and brake differences for adjacent pairs of [2P,4] rows.

    The same four-logit head supplies the normal imitation loss for both members.
    The contrast does not supervise steering, reverse or any language token.
    """
    if (
        raw.ndim != 2
        or raw.shape[1] != 4
        or raw.shape != targets.shape
        or not len(raw)
        or len(raw) % 2
    ):
        raise ValueError("Expected matching pairs of four controls")
    residual = raw[:, 1:3].float().tanh() - normalized(targets)[:, 1:3]
    return (residual[0::2] - residual[1::2]).square().mean()
