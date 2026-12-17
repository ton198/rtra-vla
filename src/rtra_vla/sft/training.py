"""Optimize joint SFT, save resumable epoch checkpoints and select by generated actions."""

import logging
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from rtra_vla.data.storage import save
from rtra_vla.data.tokenization import REVISION

from .config import Config, Stage
from .evaluation import evaluate
from .model import DrivingModel, losses
from .windows import Collator, Window

logger = logging.getLogger(__name__)


def _parameters(model: DrivingModel) -> dict[str, torch.nn.Parameter]:
    """Collect only the LoRA and action paths, excluding every frozen base tensor."""
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def restore(path: Path, model: DrivingModel, cfg: Config, split: dict) -> dict:
    """Require exactly matching base, dataset, architecture and trainable state."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["revision"], state["config"], state["split"]) != (
        REVISION,
        asdict(cfg),
        split,
    ):
        raise ValueError(f"Checkpoint provenance mismatch: {path}")
    weights = state.pop("weights")
    if weights.keys() != _parameters(model).keys():
        raise ValueError(f"Trainable keys mismatch: {path}")
    model.load_state_dict(weights, strict=False)
    return state


def _save_checkpoint(
    path: Path,
    model: DrivingModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    cfg: Config,
    split: dict,
    history: list[dict],
    stage: Stage,
    end_epoch: int,
) -> None:
    """Atomically publish one epoch including optimizer, scheduler, history and RNG."""
    state = {
        "revision": REVISION,
        "config": asdict(cfg),
        "split": split,
        "history": history,
        "stage": asdict(stage),
        "end_epoch": end_epoch,
        "weights": {k: p.detach() for k, p in _parameters(model).items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    temp.rename(path)


def _train_epoch(
    model: DrivingModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    cfg: Config,
    step: int,
) -> dict:
    """Accumulate per valid frame so tail microbatches do not receive excess weight."""
    model.train()
    model.base.model.visual.eval()
    optimizer.zero_grad(set_to_none=True)
    started = time.monotonic()
    seen = 0
    total = torch.zeros(3, device="cuda")
    n = 0
    part = torch.zeros_like(total)
    first_loss = None
    for i, batch in enumerate(loader, 1):
        target = batch.actions[batch.valid].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            components = losses(model(batch), target)
        (components.sum() * len(target)).backward()
        n += len(target)
        part += components.detach() * len(target)
        if i % cfg.accumulate and i != len(loader):
            continue
        params = list(_parameters(model).values())
        for param in params:
            if param.grad is not None:
                param.grad.div_(n)
        norm = torch.nn.utils.clip_grad_norm_(
            params, cfg.clip_norm, error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        seen += n
        total += part
        last = (part / n).tolist()
        if first_loss is None:
            first_loss = sum(last)
        if i == cfg.accumulate or step % cfg.log_steps == 0 or i == len(loader):
            logger.info(
                "step=%d text=%.5f control=%.5f reverse=%.5f grad=%.3f lr=%s fps=%.2f peak_GiB=%.2f",
                step,
                *last,
                float(norm),
                scheduler.get_last_lr(),
                seen / (time.monotonic() - started),
                torch.cuda.max_memory_allocated() / 2**30,
            )
        part.zero_()
        n = 0
    return {
        "step": step,
        "frames": seen,
        "mean_losses": (total / seen).tolist(),
        "first_loss": first_loss,
        "last_loss": sum(last),
        "seconds": time.monotonic() - started,
    }


def cosine_schedule(
    optimizer: torch.optim.Optimizer,
    updates: int,
    warmup: float,
    stage: Stage,
    peak_lrs: tuple[float, float],
    saved: dict | None,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Reset stale optimizer rates before warmup, or restore the exact next rate on resume."""
    for group, peak in zip(optimizer.param_groups, peak_lrs, strict=True):
        group["initial_lr"] = group["lr"] = peak * stage.lr_scale
    steps = updates * stage.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, round(steps * warmup), steps)
    if saved is not None:
        scheduler.load_state_dict(saved)
        for group, rate in zip(
            optimizer.param_groups, scheduler.get_last_lr(), strict=True
        ):
            group["lr"] = rate
    return scheduler


def fit(
    model: DrivingModel,
    collate: Collator,
    train: list[Window],
    validation: list[Window],
    cfg: Config,
    run: Path,
    split: dict,
    resume: Path | None,
    smoke: bool,
    extension: Stage | None = None,
) -> dict:
    """Train through the requested epochs or run a single-window memorization check."""
    groups = [
        {
            "params": [
                p
                for k, p in _parameters(model).items()
                if k.startswith("base.") == base
            ],
            "lr": lr,
        }
        for base, lr in [(True, cfg.lr), (False, cfg.action_lr)]
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    updates = math.ceil(len(train) / (cfg.batch_size * cfg.accumulate))
    stage = Stage(cfg.epochs, 1.0)
    end_epoch = cfg.epochs
    history = []
    saved = None
    if resume:
        state = restore(resume, model, cfg, split)
        history = state["history"]
        if history[-1]["train"]["step"] != len(history) * updates:
            raise ValueError("Inconsistent checkpoint step or training set size")
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        # Original checkpoints contain a single schedule with no stage metadata.
        if "stage" in state:
            stage = Stage(**state["stage"])
            end_epoch = state["end_epoch"]
        saved = state["scheduler"]
    if extension:
        if len(history) != end_epoch:
            raise ValueError("An extension requires a completed schedule")
        stage = extension
        end_epoch += stage.epochs
        saved = None
    if len(history) >= end_epoch:
        raise ValueError("Training already complete. Specify an extension to continue.")
    scheduler = cosine_schedule(
        optimizer, updates, cfg.warmup, stage, (cfg.lr, cfg.action_lr), saved
    )
    save(
        run / "summary" / "schedule.json",
        {
            "stage": asdict(stage),
            "end_epoch": end_epoch,
            "peak_lrs": scheduler.base_lrs,
            "start_step": len(history) * updates,
            "end_step": end_epoch * updates,
        },
    )
    logger.info(
        "start_step=%d peak_lrs=%s scheduler_step=%d",
        len(history) * updates,
        scheduler.base_lrs,
        scheduler.last_epoch,
    )
    val_loader = DataLoader(
        validation,
        batch_size=cfg.eval_batch_size,
        collate_fn=collate,
        num_workers=0 if smoke else 2,
    )
    for epoch in range(len(history) + 1, end_epoch + 1):
        loader = DataLoader(
            train,
            batch_size=cfg.batch_size,
            collate_fn=collate,
            shuffle=True,
            generator=torch.Generator().manual_seed(cfg.seed + epoch),
            num_workers=0 if smoke else 4,
        )
        logger.info("epoch=%d planned_total_updates=%d", epoch, end_epoch * updates)
        stats = _train_epoch(
            model, loader, optimizer, scheduler, cfg, (epoch - 1) * updates
        )
        if smoke and stats["last_loss"] >= stats["first_loss"]:
            raise RuntimeError(f"Single-window loss did not fall: {stats}")
        logger.info("training=%s, starting validation", stats)
        metrics = evaluate(
            model,
            val_loader,
            collate.processor.tokenizer,
            run / "artifacts" / f"epoch-{epoch}.jsonl",
        )
        checkpoint = run / "checkpoints" / f"epoch-{epoch}.pt"
        history.append(
            {
                "epoch": epoch,
                "train": stats,
                "metrics": metrics,
                "checkpoint": str(checkpoint),
            }
        )
        _save_checkpoint(
            checkpoint,
            model,
            optimizer,
            scheduler,
            cfg,
            split,
            history,
            stage,
            end_epoch,
        )
        if smoke:
            restore(checkpoint, model, cfg, split)
            replay = evaluate(
                model,
                val_loader,
                collate.processor.tokenizer,
                run / "artifacts" / "reloaded.jsonl",
            )
            if replay["generated"] != metrics["generated"]:
                raise RuntimeError("Checkpoint replay changed generated controls")
        best = min(
            history, key=lambda entry: entry["metrics"]["generated"]["normalized_mae"]
        )
        result = {
            "history": history,
            "best_epoch": best["epoch"],
            "best_checkpoint": best["checkpoint"],
        }
        save(run / "summary" / "metrics.json", result)
        logger.info(
            "epoch=%d generated_mae=%.6f teacher_mae=%.6f best_epoch=%d",
            epoch,
            metrics["generated"]["normalized_mae"],
            metrics["teacher"]["normalized_mae"],
            best["epoch"],
        )
    return result
