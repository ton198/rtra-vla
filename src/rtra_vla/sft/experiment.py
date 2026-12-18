"""Assemble the pinned model, run offline training or replay, and archive experiment metadata."""

import logging
import os
import platform
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from rtra_vla.data.schema import Layout
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import checksums, save, write_text
from rtra_vla.data.tokenization import REVISION, SHA256

from .config import Config, Stage
from .evaluation import evaluate
from .model import DrivingModel
from .training import fit, restore
from .windows import Collator, Window, split_windows

logger = logging.getLogger(__name__)


def load_model(path: Path, cfg: Config) -> tuple[DrivingModel, Collator]:
    """Load the local snapshot only and exclude all reserved and unassigned vocabulary IDs."""
    if (
        sha256(path / "model.safetensors")
        != "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
    ):
        raise ValueError("Qwen3-VL weight hash mismatch")
    if sha256(path / "tokenizer.json") != SHA256:
        raise ValueError("Tokenizer hash mismatch")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    tokenizer = processor.tokenizer
    forbidden = sorted(
        set(tokenizer.get_added_vocab().values())
        | set(range(len(tokenizer), base.config.text_config.vocab_size))
    )
    model = DrivingModel(
        base, cfg.rank, cfg.alpha, cfg.head_width, cfg.embedding_width, forbidden
    ).cuda()
    logger.info(
        "trainable=%d total=%d",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        sum(p.numel() for p in model.parameters()),
    )
    return model, Collator(processor, cfg.prompt, cfg.width, cfg.height)


@torch.no_grad()
def check_model(model: DrivingModel, collate: Collator, window: Window) -> None:
    """Probe real-weight causal isolation, numerical scale and self-generated replay."""
    model.eval()
    b = collate([window])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original = model(b).raw.float()
        b.actions[0, 0, 1] = 1 - b.actions[0, 0, 1]
        b.pixels[int(b.grid[0].prod()) :].zero_()
        torch.testing.assert_close(original[0], model(b).raw.float()[0])
        b = collate([window])
        generated = model.generate(b)
        for t, r in enumerate(b.readouts):
            b.ids[0, r + 1 - generated.tokens.size(1) : r + 1] = generated.tokens[
                t
            ].cpu()
        replay = model(b)
        delta = (generated.raw.float() - replay.raw.float()).abs().max().item()
        act = (
            model.action_embedding(b.actions.cuda()).float().norm(dim=-1).mean().item()
        )
        word = (
            model.base.get_input_embeddings()(window.decisions.cuda())
            .float()
            .norm(dim=-1)
            .mean()
            .item()
        )
        logger.info(
            "window=%s shape=%s replay_max_abs=%.5f action_norm=%.3f word_norm=%.3f",
            window.clip,
            b.ids.shape,
            delta,
            act,
            word,
        )
        if not (0.05 < act / word < 20 and delta < 0.15):
            raise RuntimeError(
                "Unexpected embedding scale or cached replay disagreement"
            )


def load_windows(root: Path, cfg: Config) -> tuple[list[Window], list[Window], dict]:
    """Resolve the SFT split and release fingerprints used by checkpoint validation."""
    train, val = split_windows(
        root, cfg.datasets, cfg.frames, cfg.seed, cfg.validation_clips
    )
    split = {
        "train": sorted({w.clip for w in train}),
        "validation": sorted({w.clip for w in val}),
        "checksums": {
            v: sha256(Layout(root, v).dataset / "SHA256SUMS") for v in cfg.datasets
        },
    }
    return train, val, split


def _execute(
    root: Path,
    run: Path,
    cfg: Config,
    base: Path,
    mode: str,
    checkpoint: Path | None,
    extension: Stage | None = None,
) -> dict:
    """Keep smoke training, standalone evaluation and full training on one input contract."""
    torch.manual_seed(cfg.seed)
    train, val, split = load_windows(root, cfg)
    save(run / "summary" / "split.json", split)
    logger.info(
        "train=%d windows/%d frames validation=%d windows/%d frames",
        len(train),
        sum(len(w.images) for w in train),
        len(val),
        sum(len(w.images) for w in val),
    )
    model, collate = load_model(base, cfg)
    if mode == "evaluate":
        restore(checkpoint, model, cfg, split)
        scores = evaluate(
            model,
            DataLoader(
                val, batch_size=cfg.eval_batch_size, collate_fn=collate, num_workers=2
            ),
            collate.processor.tokenizer,
            run / "artifacts" / "evaluation.jsonl",
        )
        save(run / "summary" / "metrics.json", scores)
        return scores
    smoke = mode == "smoke"
    if smoke:
        check_model(model, collate, train[0])
        train = [train[0]] * 16
        val = val[:2]
    result = fit(
        model, collate, train, val, cfg, run, split, checkpoint, smoke, extension
    )
    return result["history"][result["best_epoch"] - 1]["metrics"]


def _utc() -> str:
    """Return an explicit UTC timestamp for the run ledger."""
    return datetime.now(UTC).isoformat()


@contextmanager
def archive(
    run: Path,
    cfg: Config,
    settings: dict,
    base: Path,
    mode: str,
    checkpoint: Path | None,
    metadata: dict,
) -> Iterator[dict]:
    """Allocate an exclusive run, then archive supplied evaluation scores or failure details."""
    run_id = run.name
    summary = run / "summary"
    run.mkdir(parents=True, exist_ok=False)
    for folder in (summary, run / "logs", run / "artifacts", run / "checkpoints"):
        folder.mkdir()
    handler = logging.FileHandler(run / "logs" / "training.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger("rtra_vla").addHandler(handler)
    info = {
        "run_id": run_id,
        "status": "running",
        "start": _utc(),
        "mode": mode,
        "seed": cfg.seed,
        "command": sys.argv,
        "pid": os.getpid(),
        "model": str(base),
        "revision": REVISION,
        "datasets": cfg.datasets,
        **metadata,
        "source_checkpoint": str(checkpoint) if checkpoint else None,
        "output": str(run),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
    }
    try:
        info["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        info["lock_sha256"] = sha256(Path("uv.lock"))
        save(summary / "config.json", settings)
        save(summary / "run.json", info)
        info["gpu"] = torch.cuda.get_device_name()
        ledger = {}
        yield ledger
        if "scores" in ledger:
            scores = ledger["scores"]
            report = (
                f"# {run_id}\n\n{mode} completed on {info['gpu']}. "
                f"Generated normalized clip MAE {scores['generated']['normalized_mae']:.6f}, "
                f"teacher-forced {scores['teacher']['normalized_mae']:.6f}. "
                f"Evaluated {scores['generated']['frames']} frames. "
                "Offline replay uses expert action history. It does not measure closed-loop driving.\n"
            ) + ledger.get("report", "")
        else:
            report = ledger["report"]
        info["status"] = "success"
    except BaseException as error:
        info["status"] = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        )
        report = f"# {run_id}\n\n{type(error).__name__} {error}\n"
        logger.exception("Run failed")
        raise
    finally:
        info["end"] = _utc()
        save(summary / "run.json", info)
        write_text(summary / "report.md", report)
        checksums(summary)
        logging.getLogger("rtra_vla").removeHandler(handler)
        handler.close()


def run_experiment(
    root: Path,
    run_id: str,
    cfg: Config,
    base: Path,
    mode: str,
    checkpoint: Path | None,
    extension: Stage | None = None,
) -> None:
    """Exclusively allocate a new run and finalize a checksummed summary even on failure."""
    run = root / "runs" / "002-sft" / Layout(root, run_id).version
    if mode == "smoke":
        cfg = replace(cfg, batch_size=1, accumulate=1, epochs=1, log_steps=1)
    with archive(
        run,
        cfg,
        asdict(cfg),
        base,
        mode,
        checkpoint,
        {"extension": asdict(extension) if extension else None},
    ) as ledger:
        scores = _execute(root, run, cfg, base, mode, checkpoint, extension)
        ledger["scores"] = scores
