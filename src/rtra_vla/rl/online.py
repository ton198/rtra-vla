"""Collect closed-loop decisions, credit executed trajectories and replay sliding prefixes."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from rtra_vla.data.schema import Action
from rtra_vla.data.tokenization import BUDGET
from rtra_vla.sft.model import DrivingModel, controls
from rtra_vla.sft.windows import Collator, Window
from rtra_vla.sim.interface import Observation, Simulator, Transition

from .config import Settings
from .objective import Advantages, Behavior, Distribution
from .policy import ActionPolicy, text_log_probs
from .rollout import sample_tokens
from .training import optimize


@dataclass
class Decision:
    """One observed prefix with its executed action, sampled behavior and scalar reward."""

    window: Window
    command: Action
    transition: Transition
    reward: float
    behavior: Behavior | None


def driving_reward(step: Transition) -> float:
    """Reward forward lane progress and penalize unsafe closing, lane drift and impacts."""
    steer, throttle, brake, reverse = step.executed
    speed = max(0, step.observation.speed_mps)
    gap_cost = 0.0
    if step.clearance_m is not None:
        gap_cost = max(0, 1.0 + speed * 1.2 - step.clearance_m) * 0.35
    return (
        step.progress_m
        - 0.35 * step.offset_m**2
        - gap_cost
        - 0.1 * steer**2
        - 0.2 * throttle * brake
        - 0.25 * reverse
        - 12 * step.collision
        - 6 * step.offroad
    )


def frame_window(
    scene: str,
    past: list[Window],
    obs: Observation,
    frames: int,
    *,
    decision_tokens: int = BUDGET,
    variable_length: bool = False,
) -> Window:
    """Reserve K current slots, preserving only actual generated IDs for EOS history."""
    if obs.image is None:
        raise ValueError("The vision policy requires a rendered RGB observation")
    start = max(0, len(past) + 1 - frames)
    blocks = past[start:]
    if (
        type(decision_tokens) is not int
        or decision_tokens < 1
        or (
            not variable_length
            and any(
                not isinstance(w.decisions, Tensor)
                or w.decisions.size(-1) != decision_tokens
                for w in blocks
            )
        )
    ):
        raise ValueError("Expected a consistent positive decision width")
    history = [w.decisions[-1] for w in blocks] + [
        torch.zeros(decision_tokens, dtype=torch.long)
    ]
    return Window(
        scene,
        start,
        [w.images[-1] for w in blocks] + [obs.image],
        [w.speeds[-1] for w in blocks] + [obs.speed_mps],
        history if variable_length else torch.stack(history),
        torch.stack([w.actions[-1] for w in blocks] + [torch.zeros(4)]),
    )


@dataclass(frozen=True)
class Readout:
    """Greedy current frame tokens [K], hK [D] and four physical action values."""

    tokens: Tensor
    hidden: Tensor
    action: Action


@torch.no_grad()
def greedy_readout(model: DrivingModel, collate: Collator, window: Window) -> Readout:
    """Generate exactly the current frame from completed history, returning CPU tensors."""
    batch = collate([window])
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=model.action_type.is_cuda
    ):
        tokens, h = model.decode(model.prepare(batch), batch.readouts[-1:])
        action = controls(model.head(h))[0, 0]
    return Readout(tokens[0, 0].cpu(), h[0, 0].cpu(), tuple(action.tolist()))


@torch.no_grad()
def _decide(
    model: DrivingModel, collate: Collator, window: Window, cfg: Settings | None
) -> tuple[Tensor, Action, Behavior | None]:
    """Prefill completed history, generate only the current K tokens and submit one action."""
    if cfg is None:
        current = greedy_readout(model, collate, window)
        return current.tokens, current.action, None
    batch = collate([window])
    x = model.prepare(batch)
    tokens, h, logp = sample_tokens(model, x, batch.readouts[-1:], cfg.temperature)
    samples = ActionPolicy(model.head(h), cfg.sigma).sample(1)
    action = samples.actions[0, 0, 0]
    behavior = Behavior(tokens, samples.latent, logp, samples.logp)
    return tokens[0, 0].cpu(), tuple(action.tolist()), behavior


@torch.no_grad()
def episode(
    world: Simulator,
    model: DrivingModel,
    collate: Collator,
    scene: int,
    frames: int,
    horizon: int,
    cfg: Settings | None,
    reward: Callable[[Transition], float] = driving_reward,
) -> list[Decision]:
    """Reset history, then alternate one observation, one command and one environment tick."""
    obs = world.reset(scene)
    past = []
    for _ in range(horizon):
        w = frame_window(str(scene), [row.window for row in past], obs, frames)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=model.action_type.is_cuda
        ):
            tokens, command, behavior = _decide(model, collate, w, cfg)
        step = world.step(command)
        w.decisions[-1] = tokens
        w.actions[-1] = torch.tensor(step.executed)
        past.append(Decision(w, command, step, reward(step), behavior))
        if step.done:
            break
        obs = step.observation
    return past


@torch.no_grad()
def credit(
    rewards: list[list[float]], gamma: float, epsilon: float, device: torch.device
) -> Advantages:
    """Use discounted return for both policies, comparing live siblings at the same time only."""
    lengths = torch.tensor([len(row) for row in rewards], device=device)
    if len(rewards) < 2 or min(map(len, rewards)) < 1:
        raise ValueError("Need at least two nonempty trajectories from the same scene")
    width = max(map(len, rewards))
    live = torch.arange(width, device=device)[None, :] < lengths[:, None]
    returns = torch.zeros(len(rewards), width, device=device)
    returns[live] = torch.tensor(
        [r for row in rewards for r in row], device=device, dtype=torch.float32
    )
    for t in range(width - 2, -1, -1):
        returns[:, t] += gamma * returns[:, t + 1]
    count = live.sum(0)
    centered = (returns - returns.sum(0) / count) * live
    std = (centered.square().sum(0) / count).sqrt()
    active = live & (std > epsilon)
    adv = (centered / (std + epsilon) * active)[live].view(-1, 1)
    n = active.sum()
    return Advantages(adv, adv.unsqueeze(-1), n, n)


def _predict(
    policy: DrivingModel, collate: Collator, windows: list[Window], temperature: float
) -> Distribution:
    """Score just the latest action and its K token positions per causal sliding prefix."""
    batch = collate(windows)
    device = policy.action_type.device
    x = policy.prepare(batch)
    hidden = policy.hidden(x, batch.mask.to(device))
    ends = torch.tensor(batch.readouts, device=device)[x.valid.sum(1) - 1]
    rows = torch.arange(len(windows), device=device)
    cols = ends[:, None] - torch.arange(BUDGET, 0, -1, device=device)
    logits = policy.base.lm_head(hidden[rows[:, None], cols]).index_fill(
        -1, policy.forbidden, float("-inf")
    )
    return Distribution(
        text_log_probs(logits, temperature).unsqueeze(1),
        policy.head(hidden[rows, ends]).unsqueeze(1),
    )


def learn(
    model: DrivingModel,
    reference: DrivingModel,
    optimizer: torch.optim.AdamW,
    collate: Collator,
    paths: list[list[Decision]],
    cfg: Settings,
    clip_norm: float,
) -> dict:
    """Update from independently executed trajectories beginning in one matched scene."""
    steps = [d for path in paths for d in path]
    if len({d.window.clip for d in steps}) != 1 or any(
        d.behavior is None for d in steps
    ):
        raise ValueError("Expected sampled trajectories for a single scene")
    adv = credit(
        [[d.reward for d in path] for path in paths],
        cfg.gamma,
        cfg.epsilon,
        model.action_type.device,
    )
    if not adv.text_count.item():
        raise RuntimeError("No informative group for an online update")
    behavior = Behavior(
        **{
            key: torch.cat([getattr(d.behavior, key) for d in steps])
            for key in Behavior.__annotations__
        }
    )

    def predict(policy: DrivingModel, rows: slice) -> Distribution:
        """Rebuild the identical observations and confirmed past controls for either policy."""
        return _predict(
            policy, collate, [d.window for d in steps[rows]], cfg.temperature
        )

    _, stats = optimize(
        model, reference, optimizer, predict, behavior, adv, cfg, clip_norm
    )
    stats["active_fraction"] = adv.text_count.item() / len(steps)
    return stats
