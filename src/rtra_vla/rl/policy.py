"""Distributions over reasoning IDs and physical actions. The SFT head supplies raw means."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from rtra_vla.sft.model import controls


def text_log_probs(logits: Tensor, temperature: float) -> Tensor:
    """Scale masked [...,V] logits, using a finite zero-mass sentinel for exact KL."""
    return (
        (logits.float() / temperature)
        .masked_fill(logits.isneginf(), -1e9)
        .log_softmax(-1)
    )


@dataclass
class ActionSamples:
    """Latent [...,M,4] contains pre-tanh z and the sampled bit, with joint log density."""

    latent: Tensor
    actions: Tensor
    logp: Tensor


class ActionPolicy:
    """Independent fixed-scale Gaussians and one Bernoulli for each [...,4] readout."""

    def __init__(self, raw: Tensor, sigma: list[float]) -> None:
        """Keep probability calculations in float32 even under autocast."""
        self.mean = raw[..., :3].float()
        self.logit = raw[..., 3].float()
        self.std = self.mean.new_tensor(sigma)

    @torch.no_grad()
    def sample(self, count: int) -> ActionSamples:
        """Draw independent controls, retaining latents for stable density near saturation."""
        shape = (*self.logit.shape, count)
        z = self.mean.unsqueeze(-2) + self.std * torch.randn(
            *shape, 3, device=self.mean.device
        )
        bit = torch.bernoulli(self.logit.sigmoid().unsqueeze(-1).expand(shape))
        latent = torch.cat([z, bit.unsqueeze(-1)], -1)
        actions = controls(torch.cat([z, (bit - 0.5).unsqueeze(-1)], -1))
        return ActionSamples(latent, actions, self.log_prob(latent))

    def log_prob(self, latent: Tensor) -> Tensor:
        """Evaluate joint physical log density [...,M], including both half-range factors."""
        z = latent[..., :3]
        delta = (z - self.mean.unsqueeze(-2)) / self.std
        gaussian = -0.5 * (delta.square() + math.log(2 * math.pi)) - self.std.log()
        log_jac = 2 * (math.log(2) - z - F.softplus(-2 * z))
        bit = F.binary_cross_entropy_with_logits(
            self.logit.unsqueeze(-1).expand_as(latent[..., 3]),
            latent[..., 3],
            reduction="none",
        )
        return (gaussian - log_jac).sum(-1) + 2 * math.log(2) - bit

    def divergence(self, other: "ActionPolicy") -> Tensor:
        """Compute analytic forward KL [...], invariant to the shared bijection."""
        normal = (
            ((self.mean - other.mean) / other.std).square()
            + (self.std / other.std).square()
            - 1
            + 2 * (other.std.log() - self.std.log())
        ).sum(-1) / 2
        binary = (
            self.logit.sigmoid() * (self.logit - other.logit)
            + F.softplus(other.logit)
            - F.softplus(self.logit)
        )
        return normal + binary
