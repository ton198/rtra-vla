"""Fit the two native action MLPs with same-state expert labels.

Generation and expert collection live outside this module. Only decoder warmup
can reuse hK directly. Joint updates replay the recorded token and action history.
An optional matched batch contrasts two real drives with the same command prefix.
"""

import hashlib
import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from rtra_vla.data.schema import Action
from rtra_vla.data.sources import sha256
from rtra_vla.data.tokenization import BUDGET, REVISION
from rtra_vla.sft.evaluation import action_metrics
from rtra_vla.sft.model import DrivingModel, action_losses, controls

from .pedals import pedal_difference_loss
from .policy import Camera, Decision

logger = logging.getLogger(__name__)


@contextmanager
def deterministic_kernels(deterministic: bool) -> Iterator[None]:
    """Optionally require deterministic kernels during fitting and restore global settings."""
    if not deterministic:
        yield
        return
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)


@dataclass(frozen=True)
class Sample:
    """One state and a separate four-dimensional expert target for that state."""

    clip: str
    decision: Decision
    teacher: Action


def validate_pair_weight(weight: float) -> None:
    """Accept zero as the ordinary-loss control under the exact same paired sampler."""
    if type(weight) not in (float, int) or not math.isfinite(weight) or weight < 0:
        raise ValueError("Expected a finite nonnegative contrast weight")


def pairs_per_batch(size: int) -> int:
    """Reserve half the batch for complete pairs, two positions per pair."""
    if size < 4 or size % 4:
        raise ValueError("Matched minibatch size must be divisible by four")
    return size // 4


@dataclass(frozen=True)
class MatchedPairs:
    """Each original example is already in the regular pool. Its second drive is extra."""

    examples: list[tuple[Sample, Sample]]
    weight: float

    def __post_init__(self) -> None:
        """Require actual pairs even when computing the zero-contrast control."""
        if not self.examples:
            raise ValueError("Expected matched recordings")
        validate_pair_weight(self.weight)

    def draw(self, count: int, rng: np.random.Generator) -> list[Sample]:
        """Keep both members of a uniformly sampled pair adjacent in the minibatch."""
        indices = rng.integers(0, len(self.examples), count)
        return [item for i in indices for item in self.examples[i]]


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


def action_state(camera: Camera, prompt: str) -> dict:
    """Capture both action interfaces and the exact camera contract for torch.save."""
    return {
        "weights": weights(camera.model),
        "revision": REVISION,
        "prompt": prompt,
        "frame_question": camera.collate.frame_question,
        "plain_speed": camera.collate.plain_speed,
        "decision_tokens": camera.decision_tokens,
        "frames": camera.frames,
        "size": camera.collate.size,
        "fingerprint": fingerprint(camera.model),
    }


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
    # Legacy checkpoints predate variable widths and always read h10.
    if state.get("decision_tokens", BUDGET) != camera.decision_tokens:
        raise ValueError(f"Decision width mismatch at {path}")
    # Older runs had no per-frame question.
    if state.get("frame_question") != camera.collate.frame_question:
        raise ValueError(f"Frame question mismatch at {path}")
    if state.get("plain_speed", False) != camera.collate.plain_speed:
        raise ValueError(f"Speed format mismatch at {path}")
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


def moving_brake(sample: Sample) -> bool:
    """Identify expert braking on a moving vehicle, excluding the stationary hold."""
    return abs(sample.decision.window.speeds[-1]) >= 0.05 and sample.teacher[2] > 0.05


def fit(
    camera: Camera,
    data: list[Sample],
    budget: Budget,
    rng: np.random.Generator,
    clip_norm: float,
    checkpoint: Path,
    prompt: str,
    pairs: MatchedPairs | None = None,
    *,
    brake_weight: float = 1.0,
) -> dict:
    """Fit one stage. When supplied, pairs occupy half of each fixed-size minibatch."""
    if (
        not data
        or checkpoint.exists()
        or not math.isfinite(clip_norm)
        or clip_norm <= 0
    ):
        raise ValueError("Need fresh output, positive clipping and training examples")
    probabilities = None
    brake_draws = 0
    if brake_weight != 1:
        flags = np.array([moving_brake(s) for s in data])
        weights_by_frame = np.where(flags, brake_weight, 1.0)
        probabilities = weights_by_frame / weights_by_frame.sum()
    pair_count = pairs_per_batch(budget.batch) if pairs is not None else 0
    evaluation = (
        data if pairs is None else data + [other for _, other in pairs.examples]
    )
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
    start = score(camera, evaluation, budget)
    logger.info(
        "%s start frames=%d MAE=%.5f MSE=%.5f",
        checkpoint.stem,
        len(evaluation),
        start["normalized_mae"],
        start["mse"],
    )
    trace = []
    contrasts = []
    for i in range(budget.updates):
        multiplier = budget.multiplier(i)
        for group, peak in zip(optimizer.param_groups, peaks, strict=True):
            group["lr"] = peak * multiplier
        count = budget.batch - 2 * pair_count
        if probabilities is None:
            indices = rng.integers(0, len(data), count)
        else:
            indices = rng.choice(len(data), size=count, p=probabilities)
            brake_draws += int(flags[indices].sum())
        batch = pairs.draw(pair_count, rng) if pairs is not None else []
        batch.extend(data[index] for index in indices)
        model.zero_grad(set_to_none=True)
        prediction = _prediction(camera, batch, joint)
        target = prediction.new_tensor([s.teacher for s in batch])
        objective = action_losses(prediction, target).sum()
        if pairs is not None:
            delta = pedal_difference_loss(
                prediction[: 2 * pair_count], target[: 2 * pair_count]
            )
            contrasts.append(delta.detach())
            objective = objective + pairs.weight * delta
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
    end = score(camera, evaluation, budget)
    logger.info(
        "%s end MAE=%.5f MSE=%.5f", checkpoint.stem, end["normalized_mae"], end["mse"]
    )
    torch.save(
        {
            **action_state(camera, prompt),
            "optimizer": optimizer.state_dict(),
            "rng": rng.bit_generator.state,
        },
        checkpoint,
    )
    means = torch.stack(trace).mean(0).tolist()
    return {
        "samples": len(evaluation),
        "omitted_replies": sum(len(s.decision.omitted_replies) for s in evaluation),
        "moving_brake_frames": sum(map(moving_brake, data)),
        "weighted_brake_draws": brake_draws if probabilities is not None else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "pairs_per_batch": pair_count,
        "mean_difference_mse": torch.stack(contrasts).mean().item()
        if contrasts
        else None,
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
