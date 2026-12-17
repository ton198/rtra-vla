"""Group-relative advantages and separately normalized surrogate and KL terms."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .config import Settings
from .policy import ActionPolicy
from .reward import returns


@dataclass
class Advantages:
    """Zero for inactive groups. Counts normalize over the entire rollout batch."""

    text: Tensor
    action: Tensor
    text_count: Tensor
    action_count: Tensor


def _standardize(values: Tensor, axis: int, epsilon: float) -> tuple[Tensor, Tensor]:
    """Exclude low-spread groups from both the gradient and its denominator."""
    std, mean = torch.std_mean(values, dim=axis, correction=0, keepdim=True)
    active = std > epsilon
    adv = (values - mean) / (std + epsilon)
    return adv.masked_fill(~active, 0), active.sum() * values.size(axis)


@torch.no_grad()
def advantages(scores: Tensor, gamma: float, epsilon: float) -> Advantages:
    """Compare [B,G,T,M] scores across G for text and across M for actions."""
    text, nt = _standardize(returns(scores, gamma), 1, epsilon)
    action, na = _standardize(scores, -1, epsilon)
    return Advantages(text.flatten(0, 1), action.flatten(0, 1), nt, na)


def surrogate(log_ratio: Tensor, advantage: Tensor, clip: float) -> Tensor:
    """Return the summed clipped loss for one trajectory microbatch."""
    ratio = log_ratio.exp()
    return -torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
    ).sum()


@dataclass
class Distribution:
    """Full [N,T,K,V] text log probabilities and [N,T,4] raw action parameters."""

    text: Tensor
    raw: Tensor


@dataclass
class Behavior:
    """Sampled prefix IDs, pre-transform action draws and frozen behavior likelihoods."""

    tokens: Tensor
    latent: Tensor
    text_logp: Tensor
    action_logp: Tensor


def objective(
    current: Distribution,
    reference: Distribution,
    old: Behavior,
    adv: Advantages,
    rows: slice,
    cfg: Settings,
) -> tuple[Tensor, Tensor]:
    """Return differentiable loss and detached additive diagnostics for rows of [B*G,T]."""
    logp = current.text
    text_delta = (
        logp.gather(-1, old.tokens[rows].unsqueeze(-1)).squeeze(-1)
        - old.text_logp[rows]
    )
    policy = ActionPolicy(current.raw, cfg.sigma)
    action_logp = policy.log_prob(old.latent[rows])
    action_delta = action_logp - old.action_logp[rows]
    k = logp.size(-2)
    text = surrogate(text_delta, adv.text[rows].unsqueeze(-1), cfg.clip) / (
        adv.text_count.clamp_min(1) * k
    )
    action = surrogate(
        action_delta, adv.action[rows], cfg.clip
    ) / adv.action_count.clamp_min(1)
    frames = adv.text.numel()
    probs = logp.exp()
    text_kl = (probs * (logp - reference.text)).sum() / (frames * k)
    action_kl = policy.divergence(ActionPolicy(reference.raw, cfg.sigma)).sum() / frames
    loss = (
        text
        + cfg.action_weight * action
        + cfg.text_kl * text_kl
        + cfg.action_kl * action_kl
    )
    with torch.no_grad():
        stats = torch.stack(
            [
                loss,
                text,
                action,
                text_kl,
                action_kl,
                -(probs * logp).sum() / (frames * k),
                text_delta.expm1().abs().sum() / (frames * k),
                action_delta.expm1().abs().sum() / adv.action.numel(),
            ]
        )
    return loss, stats
