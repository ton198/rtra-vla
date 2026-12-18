"""Branch frozen multimodal inputs, sample offline trajectories and replay their prefixes."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from rtra_vla.data.tokenization import BUDGET
from rtra_vla.sft.model import DrivingModel, Inputs
from rtra_vla.sft.windows import Batch

from .config import Settings
from .objective import Advantages, Behavior, Distribution, advantages
from .policy import ActionPolicy, text_log_probs
from .reward import rewards


@dataclass
class Rollout:
    """One frozen batch. Window-major rows contain G independent trajectories each."""

    inputs: Inputs
    readouts: list[int]
    old: Behavior
    adv: Advantages
    actions: Tensor
    scores: Tensor


def branch(x: Inputs, indices: Tensor) -> Inputs:
    """Select dense equal-length window rows while retaining flattened DeepStack order."""
    n = len(x.valid)
    return Inputs(
        x.embeddings[indices],
        x.positions[:, indices],
        x.images[indices],
        [
            layer.reshape(n, -1, layer.size(-1))[indices].flatten(0, 1)
            for layer in x.deep
        ],
        x.valid[indices],
    )


def with_tokens(
    model: DrivingModel, x: Inputs, readouts: list[int], tokens: Tensor
) -> Inputs:
    """Insert [N,T,K] IDs at decision slots while preserving all expert action slots."""
    emb = x.embeddings.clone()
    cols = torch.tensor(readouts, device=tokens.device)[:, None] - torch.arange(
        BUDGET - 1, -1, -1, device=tokens.device
    )
    emb[:, cols] = model.base.get_input_embeddings()(tokens)
    return replace(x, embeddings=emb)


@torch.no_grad()
def sample_tokens(
    model: DrivingModel, x: Inputs, readouts: list[int], temperature: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Sample [N,T,K] tokens and log probabilities with their [N,T,D] final states."""
    logs = []

    def choose(logits: Tensor) -> Tensor:
        """Sample from the entire allowed vocabulary using independent exponential races."""
        lp = text_log_probs(logits, temperature)
        ids = (lp - torch.empty_like(lp).exponential_().log()).argmax(-1, keepdim=True)
        logs.append(lp.gather(-1, ids))
        return ids

    ids, hidden = model.decode(x, readouts, choose)
    return ids, hidden, torch.cat(logs, -1).reshape_as(ids)


@torch.no_grad()
def rollout(model: DrivingModel, batch: Batch, cfg: Settings) -> Rollout:
    """Encode each window once and feed back only its recorded actions after each hK."""
    if not batch.valid.all():
        raise ValueError("Rollout requires dense windows")
    x = model.prepare(batch)
    n = len(x.valid)
    g = cfg.trajectories
    idx = torch.arange(n, device=x.valid.device).repeat_interleave(g)
    ids, hidden, logp = sample_tokens(
        model, branch(x, idx), batch.readouts, cfg.temperature
    )
    policy = ActionPolicy(model.head(hidden), cfg.sigma)
    samples = policy.sample(cfg.candidates)
    scores = rewards(
        samples.actions.unflatten(0, (n, g)),
        batch.actions.to(ids.device),
        cfg.reverse_cost,
    )
    old = Behavior(ids, samples.latent, logp, samples.logp)
    return Rollout(
        x,
        batch.readouts,
        old,
        advantages(scores, cfg.gamma, cfg.epsilon),
        samples.actions,
        scores,
    )


def replay(
    model: DrivingModel, data: Rollout, rows: slice, cfg: Settings
) -> Distribution:
    """Teacher-force only sampled IDs. Reuse frozen vision and action embeddings for either model."""
    ids = data.old.tokens[rows]
    indices = (
        torch.arange(len(data.old.tokens), device=ids.device)[rows] // cfg.trajectories
    )
    x = with_tokens(model, branch(data.inputs, indices), data.readouts, ids)
    hidden = model.hidden(x)
    ends = torch.tensor(data.readouts, device=ids.device)
    prev = ends[:, None] - torch.arange(BUDGET, 0, -1, device=ids.device)
    logits = model.base.lm_head(hidden[:, prev])
    logits = logits.index_fill(-1, model.forbidden, float("-inf"))
    return Distribution(
        text_log_probs(logits, cfg.temperature), model.head(hidden[:, ends])
    )
