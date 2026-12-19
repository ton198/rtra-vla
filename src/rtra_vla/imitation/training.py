"""Fit the two native action MLPs with same-state expert labels.

Generation and expert collection live outside this module. Only decoder warmup
can reuse h10 directly. Joint updates replay the recorded token and action history.
"""

import hashlib
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from rtra_vla.data.schema import Action
from rtra_vla.data.sources import sha256
from rtra_vla.data.tokenization import REVISION
from rtra_vla.sft.evaluation import action_metrics
from rtra_vla.sft.model import DrivingModel, action_losses, controls

from .policy import Camera, Decision

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Sample:
    """One state and a separate four-dimensional expert target for that state."""

    clip: str
    decision: Decision
    teacher: Action


@dataclass(frozen=True)
class Budget:
    """AdamW settings for one phase. Encoder LR zero selects decoder warmup."""

    updates: int
    batch: int
    head_lr: float
    encoder_lr: float
    end_ratio: float = 1.0

    def __post_init__(self) -> None:
        """Reject invalid sample counts and learning rates at configuration load."""
        if not all(type(n) is int and n > 0 for n in (self.batch, self.updates)):
            raise ValueError(
                "Batch size and number of updates must be positive integers"
            )
        if not (
            0 < self.head_lr < 0.1
            and 0 <= self.encoder_lr < 0.1
            and 0 < self.end_ratio <= 1
        ):
            raise ValueError("Invalid learning rate")

    def multiplier(self, index: int) -> float:
        """Scale both rates by the same cosine with a configurable final fraction."""
        if not 0 <= index < self.updates:
            raise IndexError(index)
        fraction = index / max(1, self.updates - 1)
        return (
            self.end_ratio
            + (1 - self.end_ratio) * (1 + math.cos(math.pi * fraction)) / 2
        )


def validate_logits(logits: list[float]) -> None:
    """Reject malformed physical-action logit priors before allocating a GPU."""
    if (
        not isinstance(logits, list)
        or len(logits) != 4
        or not all(type(z) in (int, float) and math.isfinite(z) for z in logits)
    ):
        raise ValueError("Expected four finite initial logits")


@torch.no_grad()
def initialize_output(model: DrivingModel, logits: list[float]) -> None:
    """Start with constant prior logits. The entire two-layer decoder stays trainable."""
    validate_logits(logits)
    layer = model.head[-1]
    layer.weight.zero_()
    layer.bias.copy_(layer.bias.new_tensor(logits))


def weights(model: DrivingModel) -> dict[str, Tensor]:
    """Include both MLPs and the action type vector, even when one side is frozen."""
    return {
        name: p.detach()
        for name, p in model.named_parameters()
        if name == "action_type" or name.startswith(("project.", "head."))
    }


def fingerprint(model: DrivingModel) -> dict[str, str]:
    """Hash exact fp32 parameters separately to verify stage isolation and paired starts."""
    sums = {"encoder": hashlib.sha256(), "decoder": hashlib.sha256()}
    for name, value in weights(model).items():
        digest = sums["decoder" if name.startswith("head.") else "encoder"]
        digest.update(name.encode())
        digest.update(value.contiguous().cpu().numpy().tobytes())
    return {key: val.hexdigest() for key, val in sums.items()}


def restore(path: Path, checksum: str, camera: Camera, prompt: str) -> None:
    """Restore the saved MLPs strictly against their model revision, prompt and hash."""
    if sha256(path) != checksum:
        raise ValueError(f"Invalid checkpoint checksum at {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["revision"], state["prompt"], state["frames"], state["size"]) != (
        REVISION,
        prompt,
        camera.frames,
        camera.collate.size,
    ):
        raise ValueError(f"Expected an identical frozen camera at {path}")
    # Older runs had no per-frame question.
    if state.get("frame_question") != camera.collate.frame_question:
        raise ValueError(f"Frame question mismatch at {path}")
    if state["weights"].keys() != weights(camera.model).keys():
        raise ValueError("Action-only checkpoint required")
    camera.model.load_state_dict(state["weights"], strict=False)
    if state["fingerprint"] != fingerprint(camera.model):
        raise ValueError("Restored parameters differ from the saved weights")


def _prediction(camera: Camera, batch: list[Sample], joint: bool) -> Tensor:
    """Compute [B,4] raw logits with a fresh causal pass whenever the encoder changes."""
    rows = [s.decision for s in batch]
    if joint:
        return camera.replay(rows)
    return camera.model.head(torch.stack([d.hidden for d in rows]))


@torch.no_grad()
def score(camera: Camera, data: list[Sample], budget: Budget) -> dict:
    """Evaluate all aggregated states on recorded tokens, separate from autonomous driving."""
    predictions = [
        _prediction(camera, data[start : start + budget.batch], budget.encoder_lr > 0)
        for start in range(0, len(data), budget.batch)
    ]
    raw = torch.cat(predictions).float().cpu()
    target = torch.tensor([s.teacher for s in data], dtype=torch.float32)
    mse, bce = action_losses(raw, target).tolist()
    return {
        "mse": mse,
        "bce": bce,
        **action_metrics(controls(raw), target, [s.clip for s in data]),
    }


def _gradient_norm(parameters: list[nn.Parameter]) -> Tensor:
    """Measure the full fp32 gradient before clipping, with zero for no active path."""
    norms = [p.grad.detach().norm() for p in parameters if p.grad is not None]
    return torch.stack(norms).norm() if norms else parameters[0].new_zeros(())


def fit(
    camera: Camera,
    data: list[Sample],
    budget: Budget,
    rng: np.random.Generator,
    clip_norm: float,
    checkpoint: Path,
    prompt: str,
) -> dict:
    """Train one fixed-budget stage, record gradient and fit diagnostics and publish weights."""
    if (
        not data
        or checkpoint.exists()
        or not math.isfinite(clip_norm)
        or clip_norm <= 0
    ):
        raise ValueError("Need fresh output, positive clipping and training examples")
    model = camera.model
    joint = budget.encoder_lr > 0
    model.project.requires_grad_(joint)
    model.action_type.requires_grad_(joint)
    model.head.requires_grad_(True)
    encoder = [*model.project.parameters(), model.action_type]
    decoder = list(model.head.parameters())
    groups = [{"params": decoder, "lr": budget.head_lr}]
    if joint:
        groups.append({"params": encoder, "lr": budget.encoder_lr})
    optimizer = torch.optim.AdamW(groups)
    peaks = [group["lr"] for group in optimizer.param_groups]
    before = fingerprint(model)
    start = score(camera, data, budget)
    logger.info(
        "%s start frames=%d MAE=%.5f MSE=%.5f",
        checkpoint.stem,
        len(data),
        start["normalized_mae"],
        start["mse"],
    )
    trace = []
    for i in range(budget.updates):
        multiplier = budget.multiplier(i)
        for group, peak in zip(optimizer.param_groups, peaks, strict=True):
            group["lr"] = peak * multiplier
        indices = rng.integers(0, len(data), budget.batch)
        batch = [data[index] for index in indices]
        model.zero_grad(set_to_none=True)
        prediction = _prediction(camera, batch, joint)
        target = prediction.new_tensor([s.teacher for s in batch])
        objective = action_losses(prediction, target).sum()
        objective.backward()
        trace.append(
            torch.stack(
                [objective.detach(), _gradient_norm(decoder), _gradient_norm(encoder)]
            )
        )
        nn.utils.clip_grad_norm_(decoder + encoder, clip_norm, error_if_nonfinite=True)
        optimizer.step()
        if (i + 1) % 25 == 0 or i + 1 == budget.updates:
            stats = torch.stack(trace[-25:]).mean(0).tolist()
            logger.info(
                "%s %d/%d loss=%.6f gradients head=%.6g encoder=%.6g",
                checkpoint.stem,
                i + 1,
                budget.updates,
                *stats,
            )
    if any(p.grad is not None or p.requires_grad for p in model.base.parameters()):
        raise RuntimeError("Unexpected backbone gradients")
    after = fingerprint(model)
    if (
        before["decoder"] == after["decoder"]
        or (before["encoder"] != after["encoder"]) != joint
    ):
        raise RuntimeError("Unexpected action parameter changes")
    end = score(camera, data, budget)
    logger.info(
        "%s end MAE=%.5f MSE=%.5f", checkpoint.stem, end["normalized_mae"], end["mse"]
    )
    torch.save(
        {
            "weights": weights(model),
            "optimizer": optimizer.state_dict(),
            "revision": REVISION,
            "prompt": prompt,
            "frame_question": camera.collate.frame_question,
            "frames": camera.frames,
            "size": camera.collate.size,
            "fingerprint": after,
            "rng": rng.bit_generator.state,
        },
        checkpoint,
    )
    means = torch.stack(trace).mean(0).tolist()
    return {
        "samples": len(data),
        "updates": budget.updates,
        "start": start,
        "end": end,
        "mean_loss": means[0],
        "final_rates": [group["lr"] for group in optimizer.param_groups],
        "head_gradient": means[1],
        "encoder_gradient": means[2],
        "initial_parameters": before,
        "parameters": after,
        "backbone_gradients": 0,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "sha256": sha256(checkpoint),
    }
