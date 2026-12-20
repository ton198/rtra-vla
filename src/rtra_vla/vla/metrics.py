"""Compute action errors on aligned predictions independently of simulator scoring."""

from collections import defaultdict

from torch import Tensor

from .model import normalized


def action_metrics(predicted: Tensor, target: Tensor, clips: list[str]) -> dict:
    """Score original-range actions [N,4], averaging normalized MAE equally across clips."""
    if len(clips) != len(target) or not clips:
        raise ValueError("Missing or misaligned clip IDs")
    errors = (predicted - target)[:, :3]
    per_frame = (normalized(predicted) - normalized(target))[:, :3].abs().mean(1)
    groups = defaultdict(list)
    for clip, value in zip(clips, per_frame.tolist(), strict=True):
        groups[clip].append(value)
    by_clip = {k: sum(v) / len(v) for k, v in groups.items()}
    p = predicted[:, 3].bool()
    y = target[:, 3].bool()
    tp = int((p & y).sum())
    positives = int(y.sum())
    requests = int(p.sum())
    return {
        "frames": len(clips),
        "clips": len(groups),
        "mae": errors.abs().mean(0).tolist(),
        "rmse": errors.square().mean(0).sqrt().tolist(),
        "normalized_mae": sum(by_clip.values()) / len(groups),
        "by_clip": by_clip,
        "reverse": {
            "positives": positives,
            "predicted": requests,
            "true_positive": tp,
            "precision": tp / requests if requests else None,
            "recall": tp / positives if positives else None,
            "f1": 2 * tp / (positives + requests) if positives + requests else None,
        },
    }
