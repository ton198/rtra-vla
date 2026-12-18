"""Accumulate microbatch gradients, log rollout diagnostics and persist resumable updates."""

import logging
import random
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor

from rtra_vla.sft.model import DrivingModel
from rtra_vla.sft.windows import Batch

from .config import Settings
from .objective import Advantages, Behavior, Distribution, objective
from .policy import ActionPolicy
from .rollout import Rollout, replay, rollout

logger = logging.getLogger(__name__)


def freeze_writeback(model: DrivingModel) -> None:
    """Keep action history and the behavior of frozen layers fixed during RL."""
    model.eval()
    model.project.requires_grad_(False)
    model.action_type.requires_grad_(False)


def configure(model: DrivingModel, cfg: Settings) -> torch.optim.AdamW:
    """Optimize only SFT adapters and the full action head."""
    freeze_writeback(model)
    adapters = [p for name, p in model.base.named_parameters() if "lora_" in name]
    if not adapters or {id(p) for p in adapters} != {
        id(p) for p in model.base.parameters() if p.requires_grad
    }:
        raise ValueError(
            "Expected exactly the language adapters to be trainable in the VLM"
        )
    return torch.optim.AdamW(
        [
            {"params": adapters, "lr": cfg.lr},
            {"params": model.head.parameters(), "lr": cfg.action_lr},
        ]
    )


def window_indices(size: int, count: int, seed: int, step: int) -> list[int]:
    """Keep window selection independent of validation, sampling noise and resume points."""
    return random.Random(f"{seed}:{step}").sample(range(size), count)


def _describe(data: Rollout) -> dict:
    """Report action marginals, candidate reward distribution and within-window repetitions."""
    scores = data.scores
    ids = data.old.tokens
    actions = data.actions.flatten(0, 2)
    return {
        "tokens": ids.numel(),
        "samples": scores.numel(),
        "reward": scores.mean().item(),
        "reward_std": scores.std(correction=0).item(),
        "reward_quantiles": scores.quantile(
            scores.new_tensor([0, 0.1, 0.5, 0.9, 1])
        ).tolist(),
        "action_mean": actions.mean(0).tolist(),
        "action_std": actions.std(0, correction=0).tolist(),
        "action_entropy_mc": -data.old.action_logp.mean().item(),
        "adjacent_repeat": (ids[:, 1:] == ids[:, :-1]).all(-1).float().mean().item(),
        "text_active": (data.adv.text_count / data.adv.text.numel()).item(),
        "action_active": (data.adv.action_count / data.adv.action.numel()).item(),
    }


@torch.no_grad()
def _anchor(old: Behavior, rows: slice, current: Distribution, cfg: Settings) -> None:
    """Fill replay likelihood buffers before any update to cancel cached-vs-full BF16 drift."""
    old.text_logp[rows] = current.text.gather(
        -1, old.tokens[rows].unsqueeze(-1)
    ).squeeze(-1)
    old.action_logp[rows] = ActionPolicy(current.raw, cfg.sigma).log_prob(
        old.latent[rows]
    )


def _grad_norm(params: list[Tensor]) -> Tensor:
    """Report a branch's global norm before joint clipping."""
    return torch.stack([p.grad.norm() for p in params if p.grad is not None]).norm()


def _epoch(
    model: DrivingModel,
    reference: DrivingModel,
    optimizer: torch.optim.AdamW,
    predict: Callable[[DrivingModel, slice], Distribution],
    adv: Advantages,
    old: Behavior,
    cfg: Settings,
    clip_norm: float,
    first: bool,
) -> dict:
    """Take one update over all trajectories. Keep denominators fixed across epochs."""
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros(8, device=old.tokens.device)
    for i in range(0, len(old.tokens), cfg.microbatch):
        rows = slice(i, i + cfg.microbatch)
        with torch.autocast(
            old.tokens.device.type, dtype=torch.bfloat16, enabled=old.tokens.is_cuda
        ):
            with torch.no_grad():
                ref = predict(reference, rows)
            current = predict(model, rows)
            if first:
                _anchor(old, rows, current, cfg)
            loss, stats = objective(current, ref, old, adv, rows, cfg)
        loss.backward()
        total += stats
        del current, ref, loss
    groups = [g["params"] for g in optimizer.param_groups]
    norms = [_grad_norm(group).item() for group in groups]
    norm = torch.nn.utils.clip_grad_norm_(
        groups[0] + groups[1], clip_norm, error_if_nonfinite=True
    )
    optimizer.step()
    names = (
        "loss",
        "text_policy",
        "action_policy",
        "text_kl",
        "action_kl",
        "text_entropy",
        "text_ratio_abs_error",
        "action_ratio_abs_error",
    )
    return {
        **dict(zip(names, total.tolist(), strict=True)),
        "grad": norm.item(),
        "lora_grad": norms[0],
        "head_grad": norms[1],
    }


def optimize(
    model: DrivingModel,
    reference: DrivingModel,
    optimizer: torch.optim.AdamW,
    predict: Callable[[DrivingModel, slice], Distribution],
    behavior: Behavior,
    adv: Advantages,
    cfg: Settings,
    clip_norm: float,
) -> tuple[Behavior, dict]:
    """Update a fixed batch of sampled prefixes with identical replay for both policies."""
    stats = {}
    old = replace(
        behavior,
        text_logp=torch.empty_like(behavior.text_logp),
        action_logp=torch.empty_like(behavior.action_logp),
    )
    stats["epochs"] = [
        _epoch(model, reference, optimizer, predict, adv, old, cfg, clip_norm, i == 0)
        for i in range(cfg.epochs)
    ]
    for name in ("text_logp", "action_logp"):
        delta = getattr(old, name) - getattr(behavior, name)
        stats[f"{name}_cache_mae"] = delta.abs().mean().item()
    return old, stats


def update(
    model: DrivingModel,
    reference: DrivingModel,
    optimizer: torch.optim.AdamW,
    batch: Batch,
    cfg: Settings,
    clip_norm: float,
    trace: Path | None = None,
) -> dict:
    """Sample once, then optimize the same detached trajectories for all policy epochs."""
    start = time.monotonic()
    device = model.action_type.device
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        data = rollout(model, batch, cfg)
    stats = _describe(data)

    def predict(policy: DrivingModel, rows: slice) -> Distribution:
        """Replay selected offline trajectories on the requested model."""
        return replay(policy, data, rows, cfg)

    old, diagnostics = optimize(
        model, reference, optimizer, predict, data.old, data.adv, cfg, clip_norm
    )
    stats.update(diagnostics)
    if trace:
        torch.save(
            {
                **vars(data.old),
                "actions": data.actions,
                "rewards": data.scores,
                "replay_text": old.text_logp,
                "replay_action": old.action_logp,
            },
            trace,
        )
    stats["seconds"] = time.monotonic() - start
    stats["tokens_per_second"] = stats["tokens"] / stats["seconds"]
    if device.type == "cuda":
        stats["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return stats


def _weights(model: DrivingModel) -> dict[str, Tensor]:
    """Select the RL delta over the pinned SFT checkpoint."""
    return {k: p.detach() for k, p in model.named_parameters() if p.requires_grad}


def checkpoint(
    path: Path,
    model: DrivingModel,
    optimizer: torch.optim.AdamW,
    provenance: dict,
    history: list[dict],
) -> None:
    """Atomically commit a completed batch with both RNG streams and selection history."""
    temp = path.with_suffix(".partial")
    torch.save(
        {
            "weights": _weights(model),
            "optimizer": optimizer.state_dict(),
            "provenance": provenance,
            "history": history,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state()
            if model.action_type.is_cuda
            else None,
        },
        temp,
    )
    temp.rename(path)


def resume(
    path: Path, model: DrivingModel, optimizer: torch.optim.AdamW, provenance: dict
) -> list[dict]:
    """Restore weights and training state only for the same split, SFT source and schedule."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["provenance"] != provenance
        or state["weights"].keys() != _weights(model).keys()
    ):
        raise ValueError(f"RL checkpoint mismatch: {path}")
    model.load_state_dict(state["weights"], strict=False)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if model.action_type.is_cuda:
        torch.cuda.set_rng_state(state["cuda_rng"])
    logger.info("loaded %s after batch %d", path, len(state["history"]))
    return state["history"]
