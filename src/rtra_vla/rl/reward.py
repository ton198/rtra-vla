"""Score sampled controls and discount branch rewards. No learned reward model."""

import torch
from torch import Tensor

from rtra_vla.sft.model import normalized


@torch.no_grad()
def rewards(actions: Tensor, expert: Tensor, reverse_cost: float) -> Tensor:
    """Compare [B,G,T,M,4] physical controls with [B,T,4] expert commands."""
    target = expert[:, None, :, None]
    error = (normalized(actions) - normalized(target))[..., :3].abs().mean(-1)
    return -error - reverse_cost * (actions[..., 3] - target[..., 3]).abs()


@torch.no_grad()
def returns(scores: Tensor, gamma: float) -> Tensor:
    """Discount [B,G,T,M] rewards over time after averaging action candidates."""
    result = scores.mean(-1)
    for t in range(result.size(-1) - 2, -1, -1):
        result[..., t] += gamma * result[..., t + 1]
    return result
