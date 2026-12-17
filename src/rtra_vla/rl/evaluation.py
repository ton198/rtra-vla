"""Cross text sources, swap heads and rebuild history for offline paired diagnostics."""

import logging
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from rtra_vla.data.storage import lines
from rtra_vla.data.tokenization import BUDGET
from rtra_vla.sft.evaluation import action_metrics
from rtra_vla.sft.model import DrivingModel, Inputs, controls
from rtra_vla.sft.windows import Batch

from .rollout import with_tokens

logger = logging.getLogger(__name__)


def paired_gain(baseline: dict, candidate: dict, seed: int) -> dict:
    """Bootstrap equal-weight clip MAE differences. Positive values favor the candidate."""
    a, b = baseline["by_clip"], candidate["by_clip"]
    if a.keys() != b.keys() or not a:
        raise ValueError("Expected the same nonempty set of clips")
    d = np.array([a[k] - b[k] for k in a])
    samples = np.random.default_rng(seed).choice(d, (10000, len(d))).mean(1)
    return {
        "gain": float(d.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "improved_clips": int((d > 0).sum()),
        "clips": len(d),
    }


def _prefix(x: Inputs, ends: list[int], t: int, remove: bool) -> tuple[Inputs, int]:
    """Discard future columns and optionally compact positions after deleting prior thoughts."""
    end = ends[t]
    keep = torch.arange(x.embeddings.size(1), device=x.valid.device) <= end
    if remove:
        for r in ends[:t]:
            keep[r + 1 - BUDGET : r + 1] = False
    visual = keep[x.images.nonzero()[:, 1]]
    pos = x.positions - (~keep).long().cumsum(0)
    return Inputs(
        x.embeddings[:, keep],
        pos[:, :, keep],
        x.images[:, keep],
        [layer[visual] for layer in x.deep],
        x.valid[:, t : t + 1],
    ), end - (t * BUDGET if remove else 0)


def _perturb(
    model: DrivingModel,
    x: Inputs,
    ends: list[int],
    tokens: Tensor,
    states: Tensor,
    generator: torch.Generator,
    remove: bool,
) -> Tensor:
    """Decode each current thought from scratch using only earlier generated text or none."""
    result = []
    for t in range(len(ends)):
        if t == 0 or (not remove and t == 1):
            result.append(states[:, t])
            continue
        prefix, end = _prefix(x, ends, t, remove)
        if not remove:
            order = torch.randperm(t, generator=generator)
            while (order == torch.arange(t)).any():
                order = torch.randperm(t, generator=generator)
            prefix = with_tokens(model, prefix, ends[:t], tokens[:, order])
        _, h = model.decode(prefix, [end])
        result.append(h[:, 0])
    return torch.stack(result, 1)


@torch.no_grad()
def compare(
    model: DrivingModel,
    reference: DrivingModel,
    batch: Batch,
    generator: torch.Generator,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Return valid-frame controls [N,4] and original reasoning IDs [N,K] for both policies."""
    x = model.prepare(batch)
    ends = batch.readouts
    rl, h = model.decode(x, ends)
    sft, s = reference.decode(x, ends)
    on_rl = with_tokens(model, x, ends, rl)
    on_sft = with_tokens(model, x, ends, sft)
    before = [r - BUDGET for r in ends]
    mask = batch.mask.to(x.valid.device)
    predictions = {
        "sft_sft": reference.head(s),
        "rl_rl": model.head(h),
        "rl_sft": reference.head(reference.hidden(on_rl, mask)[:, ends]),
        "sft_rl": model.head(model.hidden(on_sft, mask)[:, ends]),
        "teacher_rl": model.head(model.hidden(x, mask)[:, ends]),
        "rl_hidden_sft_head": reference.head(h),
        "sft_hidden_rl_head": model.head(s),
        "no_current": model.head(model.hidden(on_rl, mask)[:, before]),
        "no_history": model.head(_perturb(model, x, ends, rl, h, generator, True)),
        "shuffled": model.head(_perturb(model, x, ends, rl, h, generator, False)),
    }
    return (
        {k: controls(v[x.valid]).cpu() for k, v in predictions.items()},
        {"rl": rl[x.valid].cpu(), "sft": sft[x.valid].cpu()},
    )


@torch.inference_mode()
def diagnose(
    model: DrivingModel,
    reference: DrivingModel,
    loader: DataLoader,
    seed: int,
    destination: Path,
) -> dict:
    """Archive frame contrasts and report paired gains on matching eligible frames."""
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for i, batch in enumerate(loader, 1):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=model.action_type.is_cuda
        ):
            pred, ids = compare(model, reference, batch, generator)
        target = batch.actions[batch.valid]
        for j, (b, t) in enumerate(batch.valid.nonzero().tolist()):
            window = batch.windows[b]
            rows.append(
                {
                    "clip": window.clip,
                    "frame": window.start + t,
                    "offset": t,
                    "target": target[j].tolist(),
                    **{k: v[j].tolist() for k, v in (pred | ids).items()},
                }
            )
        logger.info("diagnostics batch=%d/%d", i, len(loader))
    lines(destination, rows)

    def metrics(name: str, start: int) -> dict:
        """Use exactly the offsets eligible for this comparison."""
        part = [r for r in rows if r["offset"] >= start]
        return action_metrics(
            torch.tensor([r[name] for r in part]),
            torch.tensor([r["target"] for r in part]),
            [r["clip"] for r in part],
        )

    scores = {name: metrics(name, 0) for name in pred}
    comparisons = {}
    for a, b, start in [
        ("sft_sft", "rl_rl", 0),
        ("sft_sft", "rl_sft", 0),
        ("sft_rl", "rl_rl", 0),
        ("sft_sft", "sft_rl", 0),
        ("rl_hidden_sft_head", "rl_rl", 0),
        ("sft_sft", "sft_hidden_rl_head", 0),
        ("no_history", "rl_rl", 1),
        ("shuffled", "rl_rl", 2),
        ("no_current", "rl_rl", 0),
    ]:
        base = metrics(a, start)
        comparisons[f"{a}_minus_{b}"] = {
            "frames": base["frames"],
            **paired_gain(base, metrics(b, start), seed),
        }
    return {"scores": scores, "paired": comparisons}
