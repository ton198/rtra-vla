"""Run paired offline experiments from a verified SFT checkpoint and archive each arm."""

import copy
import logging
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rtra_vla.data.schema import Layout
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import read, save
from rtra_vla.data.tokenization import REVISION
from rtra_vla.sft.config import Config
from rtra_vla.sft.evaluation import evaluate
from rtra_vla.sft.experiment import archive, check_model, load_model, load_windows
from rtra_vla.sft.model import DrivingModel
from rtra_vla.sft.training import restore
from rtra_vla.sft.windows import Collator, Window

from .config import Settings
from .evaluation import diagnose
from .training import checkpoint, configure, resume, update, window_indices

logger = logging.getLogger(__name__)


def _validate(
    model: DrivingModel, loader: DataLoader, collate: Collator, path: Path
) -> dict:
    """Use unmodified greedy SFT validation and count adjacent identical generations per window."""
    scores = evaluate(model, loader, collate.processor.tokenizer, path)
    rows = read(path)
    offset = repeated = pairs = 0
    for w in loader.dataset:
        part = rows[offset : offset + len(w.images)]
        repeated += sum(a["generated"] == b["generated"] for a, b in pairwise(part))
        pairs += len(part) - 1
        offset += len(part)
    scores["adjacent_repeat"] = repeated / pairs if pairs else None
    return scores


def _verify_baseline(
    model: DrivingModel,
    collate: Collator,
    loader: DataLoader,
    source: Path,
    destination: Path,
) -> None:
    """Check deterministic reasoning and actions against original SFT frame records."""
    _validate(model, loader, collate, destination)
    actual = read(destination)
    expected = read(source.parent.parent / "artifacts" / "epoch-3.jsonl")[: len(actual)]
    if not actual or actual != expected:
        raise RuntimeError("Greedy SFT replay differs from archived step 543")
    logger.info("matched %d archived SFT frames", len(actual))


def _check_update(stats: dict) -> None:
    """Fail smoke before deployment on missing gradients or an inconsistent initial policy."""
    if stats["text_logp_cache_mae"] > 0.25 or stats["action_logp_cache_mae"] > 1:
        raise RuntimeError(f"Cached and replayed policies disagree: {stats}")
    first = stats["epochs"][0]
    if min(first["lora_grad"], first["head_grad"]) <= 0 or any(
        abs(first[key]) > 1e-5
        for key in (
            "text_kl",
            "action_kl",
            "text_ratio_abs_error",
            "action_ratio_abs_error",
        )
    ):
        raise RuntimeError(f"Invalid initial policy update {first}")


def _fit(
    run: Path,
    model: DrivingModel,
    reference: DrivingModel,
    collate: Collator,
    train: list[Window],
    loader: DataLoader,
    cfg: Settings,
    sft: Config,
    provenance: dict,
    restart: Path | None,
    smoke: bool,
) -> dict:
    """Checkpoint each validation and keep a rolling recovery point between validations."""
    optimizer = configure(model, cfg)
    history = resume(restart, model, optimizer, provenance) if restart else []
    artifacts = run / "artifacts"
    metrics = run / "summary" / "metrics.json"
    for step in range(len(history) + 1, cfg.batches + 1):
        idx = window_indices(len(train), cfg.windows, sft.seed, step)
        batch = collate([train[i] for i in idx])
        stats = update(
            model,
            reference,
            optimizer,
            batch,
            cfg,
            sft.clip_norm,
            artifacts / f"rollout-{step}.pt",
        )
        logger.info("batch=%d stats=%s", step, stats)
        if smoke and step == 1:
            _check_update(stats)
        record = {
            "batch": step,
            "windows": [asdict(w) for w in batch.windows],
            "train": stats,
        }
        history.append(record)
        path = run / "checkpoints" / "latest.pt"
        if step % cfg.validate_every == 0 or step == cfg.batches:
            scores = _validate(
                model, loader, collate, artifacts / f"batch-{step}.jsonl"
            )
            path = path.with_name(f"batch-{step}.pt")
            record.update(metrics=scores, checkpoint=str(path))
            logger.info(
                "batch=%d generated_mae=%.6f teacher_mae=%.6f CE=%.5f",
                step,
                scores["generated"]["normalized_mae"],
                scores["teacher"]["normalized_mae"],
                scores["text_ce"],
            )
        checkpoint(path, model, optimizer, provenance, history)
        save(metrics, {"history": history})
        if smoke and step == 1:
            optimizer = configure(model, cfg)
            history = resume(path, model, optimizer, provenance)
            replay = _validate(model, loader, collate, artifacts / "reloaded.jsonl")
            if replay != record["metrics"]:
                raise RuntimeError("RL resume changed the validation metrics")
    best = min(
        (r for r in history if "metrics" in r),
        key=lambda r: r["metrics"]["generated"]["normalized_mae"],
    )
    result = {
        "best_checkpoint": best["checkpoint"],
        "best_batch": best["batch"],
        "history": history,
    }
    save(metrics, result)
    resume(Path(best["checkpoint"]), model, optimizer, provenance)
    result["diagnostics"] = diagnose(
        model, reference, loader, sft.seed, artifacts / "diagnostics.jsonl"
    )
    save(metrics, result)
    return result


def run_experiment(
    root: Path,
    run_id: str,
    sft: Config,
    cfg: Settings,
    smoke: bool,
    restart: Path | None,
) -> None:
    """Verify the baseline, train one arm, then diagnose its best generated-action checkpoint."""
    if smoke:
        cfg = replace(cfg, windows=2, batches=2, validate_every=1)
    run = root / "runs" / "003-continuous-rl" / Layout(root, run_id).version
    base = root / "models" / REVISION
    source = root / cfg.sft_checkpoint
    settings = {"rl": asdict(cfg), "sft": asdict(sft)}
    with archive(
        run,
        sft,
        settings,
        base,
        "smoke" if smoke else "train",
        restart,
        {"sft_checkpoint": str(source), "gamma": cfg.gamma},
    ) as ledger:
        torch.manual_seed(sft.seed)
        if sha256(source) != cfg.sft_sha256:
            raise ValueError(f"SFT digest mismatch: {source}")
        train, val, split = load_windows(root, sft)
        save(run / "summary" / "split.json", split)
        train = [w for w in train if len(w.images) == sft.frames]
        logger.info(
            "full training windows=%d validation windows=%d", len(train), len(val)
        )
        model, collate = load_model(base, sft)
        state = restore(source, model, sft, split)
        if state["history"][-1]["train"]["step"] != 543:
            raise ValueError("Expected SFT step 543")
        baseline = state["history"][-1]["metrics"]
        save(run / "summary" / "baseline.json", baseline)
        del state
        reference = copy.deepcopy(model).requires_grad_(False).eval()
        if smoke:
            check_model(model, collate, train[0])
            val = val[: sft.eval_batch_size]
        loader = DataLoader(
            val,
            batch_size=sft.eval_batch_size,
            collate_fn=collate,
            num_workers=0 if smoke else 2,
        )
        if smoke:
            _verify_baseline(
                reference, collate, loader, source, run / "artifacts" / "baseline.jsonl"
            )
        result = _fit(
            run,
            model,
            reference,
            collate,
            train,
            loader,
            cfg,
            sft,
            {"settings": settings, "split": split, "revision": REVISION},
            restart,
            smoke,
        )
        best = result["history"][result["best_batch"] - 1]
        ledger["scores"] = best["metrics"]
        paired = result["diagnostics"]["paired"]
        ledger["report"] = (
            f"\nBest batch {best['batch']}, discount {cfg.gamma}. "
            f"Matched SFT minus RL MAE {paired['sft_sft_minus_rl_rl']}. "
            f"Changing only text on SFT {paired['sft_sft_minus_rl_sft']}. "
            f"Changing only the head on SFT states {paired['sft_sft_minus_sft_hidden_rl_head']}. "
            "Intervals describe the selection clips. History utility alone cannot establish sustained computation.\n"
        )
