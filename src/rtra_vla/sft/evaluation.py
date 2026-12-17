"""Offline action and token metrics. Replay uses recorded observations and past controls."""

import json
import logging
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from rtra_vla.data.tokenization import BUDGET

from .model import DrivingModel, controls, losses, normalized

logger = logging.getLogger(__name__)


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


@torch.inference_mode()
def evaluate(
    model: DrivingModel,
    loader: DataLoader,
    tokenizer: PreTrainedTokenizerBase,
    destination: Path,
) -> dict:
    """Write frame-level predictions and return both teacher-forced and generated metrics."""
    model.eval()
    clips = []
    truth = []
    generated = []
    forced = []
    history = []
    summed = torch.zeros(3, dtype=torch.float64)
    correct = 0
    count = 0
    device = model.action_type.device
    with destination.open("x", encoding="utf-8") as stream:
        for number, batch in enumerate(loader, 1):
            target = batch.actions[batch.valid]
            labels = torch.stack(
                [batch.ids[:, r + 1 - BUDGET : r + 1] for r in batch.readouts], dim=1
            )[batch.valid]
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                teacher = model(batch)
                result = model.generate(batch)
            summed += losses(teacher, target.to(device)).cpu() * len(target)
            correct += int((teacher.tokens.cpu() == labels).sum())
            count += labels.numel()
            actual = controls(result.raw).cpu()
            forced.append(controls(teacher.raw).cpu())
            generated.append(actual)
            truth.append(target)
            texts = tokenizer.batch_decode(result.tokens.cpu().tolist())
            references = tokenizer.batch_decode(labels.tolist())
            i = 0
            for w in batch.windows:
                for j in range(w.length):
                    clips.append(w.clip)
                    history.append(j > 0)
                    row = {
                        "clip": w.clip,
                        "frame": w.start + j,
                        "reference": references[i],
                        "generated": texts[i],
                        "target": target[i].tolist(),
                        "prediction": actual[i].tolist(),
                        "teacher_prediction": forced[-1][i].tolist(),
                    }
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    i += 1
            if number == 1 or number % 5 == 0 or number == len(loader):
                logger.info(
                    "validation batch=%d/%d frames=%d", number, len(loader), len(clips)
                )
    truth = torch.cat(truth)
    generated = torch.cat(generated)
    mean = summed / len(truth)
    metrics = {
        "failed_frames": 0,
        "excluded_frames": 0,
        "teacher": action_metrics(torch.cat(forced), truth, clips),
        "generated": action_metrics(generated, truth, clips),
        "token_accuracy": correct / count,
        "text_ce": mean[0].item(),
        "control_mse": mean[1].item(),
        "reverse_bce": mean[2].item(),
    }
    if any(history):
        kept = [c for c, ok in zip(clips, history, strict=True) if ok]
        metrics["repeat_previous"] = action_metrics(
            truth.roll(1, 0)[history], truth[history], kept
        )
        metrics["generated_with_history"] = action_metrics(
            generated[history], truth[history], kept
        )
    return metrics
