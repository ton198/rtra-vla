"""Generate native driving decisions and replay their exact causal histories.

Only RGB, speed, generated tokens and action receipts enter Qwen. The episode
runner separately obtains training labels after each command is chosen.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor
from transformers import (
    GenerationConfig,
    LogitsProcessorList,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from rtra_vla.data.schema import Action
from rtra_vla.data.tokenization import BUDGET
from rtra_vla.rl.online import frame_window
from rtra_vla.sft.model import DrivingModel, Inputs, controls
from rtra_vla.sft.windows import Batch, Collator, Window
from rtra_vla.sim.interface import Observation


@dataclass(frozen=True)
class ImageTokens:
    """One frozen camera encoding. Grid is CPU [1,3], layers are device [1+deep,P,D]."""

    grid: Tensor
    layers: Tensor


@dataclass(frozen=True)
class Decision:
    """A single rolling prefix with its hK [D], retaining shared frozen image rows."""

    frame: int
    window: Window
    images: list[ImageTokens]
    hidden: Tensor
    proposal: Action
    request: Action
    omitted_replies: tuple[int, ...] = ()  # Local, zero-based past turns only.


@dataclass(frozen=True)
class HistoryDropout:
    """Use a private stream to draw one shared set of prior turns per generation batch."""

    probability: float
    rng: np.random.Generator

    def draw(self, past: int) -> tuple[int, ...]:
        """Sample past answers independently without consuming the language sampler RNG."""
        return tuple(
            i for i, p in enumerate(self.rng.random(past)) if p < self.probability
        )


def _omit_text(
    x: Inputs, readouts: list[int], decision_tokens: int, omitted: tuple[int, ...]
) -> tuple[Inputs, int]:
    """Drop only completed decision IDs after M-RoPE construction, keeping all receipts.

    No visual slot is removed, so the flattened DeepStack rows keep their order.
    The final frame still has the same K generation positions.
    """
    keep = list(range(x.embeddings.shape[1]))
    for turn in reversed(omitted):
        end = readouts[turn]
        del keep[end + 1 - decision_tokens : end + 1]
    indices = torch.tensor(keep, device=x.embeddings.device)
    reduced = replace(
        x,
        embeddings=x.embeddings.index_select(1, indices),
        positions=x.positions.index_select(-1, indices),
        images=x.images.index_select(1, indices),
    )
    return reduced, readouts[-1] - len(omitted) * decision_tokens


class QwenSampler:
    """Draw one token per row using the frozen snapshot's sampling filters and a private RNG."""

    def __init__(
        self, config: GenerationConfig, device: torch.device, seed: int
    ) -> None:
        """Use the snapshot's single-path settings, leaving EOS and width to the camera."""
        if (
            not config.do_sample
            or config.num_beams != 1
            or config.repetition_penalty != 1.0
        ):
            raise ValueError(
                "Expected single-path Qwen sampling without repetition penalty"
            )
        self.settings = {
            "temperature": config.temperature,
            "top_k": config.top_k,
            "top_p": config.top_p,
            "repetition_penalty": config.repetition_penalty,
            "seed": seed,
        }
        self._generator = torch.Generator(device=device).manual_seed(seed)
        self._filters = LogitsProcessorList(
            [
                TemperatureLogitsWarper(config.temperature),
                TopKLogitsWarper(config.top_k),
                TopPLogitsWarper(config.top_p),
            ]
        )

    def __call__(self, logits: Tensor) -> Tensor:
        """Sample int64 [B,1] from masked [B,V] logits on the generator's device."""
        # These three filters operate only on scores, never on the prefix IDs.
        scores = self._filters(None, logits.float())
        return torch.multinomial(scores.softmax(-1), 1, generator=self._generator)


@dataclass(frozen=True)
class Camera:
    """A native camera and two MLPs. Optional actuation sees only their physical output."""

    model: DrivingModel
    collate: Collator
    frames: int
    actuator: Callable[[Action], Action] | None = None
    history_text: bool = True  # False is an inference-only control.
    decision_tokens: int = BUDGET
    sampler: QwenSampler | None = None
    eos_ids: tuple[int, ...] = ()
    dropout: HistoryDropout | None = None

    def __post_init__(self) -> None:
        """Reject active adapters or an unfrozen backbone before any caching."""
        if type(self.decision_tokens) is not int or self.decision_tokens < 1:
            raise ValueError("Need a positive number of decision tokens")
        if self.dropout is not None and (self.eos_ids or not self.history_text):
            raise ValueError(
                "History dropout requires fixed-width full-history collection"
            )
        if self.eos_ids and not self.history_text:
            raise ValueError("EOS inference requires full decision history")
        if self.frames < 2 or any(
            p.requires_grad or "lora_" in k
            for k, p in self.model.base.named_parameters()
        ):
            raise ValueError("Need a frozen native backbone and at least two frames")
        self.model.eval()

    def with_prompt(self, prompt: str, *, plain_speed: bool = False) -> "Camera":
        """Select prompt and speed formatting while keeping the sampler and action readout."""
        if not prompt.strip():
            raise ValueError("Expected a nonempty driving prompt")
        return replace(
            self,
            collate=Collator(
                self.collate.processor,
                prompt,
                *self.collate.size,
                frame_question=self.collate.frame_question,
                plain_speed=plain_speed,
            ),
        )

    def natural_response(self, prompt: str, max_tokens: int) -> "Camera":
        """Switch a restored camera to an EOS-terminated inference prompt without changing weights."""
        camera = self.with_prompt(prompt)
        eos = self.model.base.generation_config.eos_token_id
        if isinstance(eos, int):
            eos = [eos]
        if not eos or not set(eos).issubset(self.model.forbidden.tolist()):
            raise ValueError("Expected reserved Qwen EOS IDs")
        return replace(camera, decision_tokens=max_tokens, eos_ids=tuple(eos))

    def _encode(self, observations: list[Observation]) -> list[ImageTokens]:
        """Encode each new RGB once. Preserve Qwen's native visual and DeepStack tokens."""
        batch = self.collate([frame_window("rgb", [], obs, 1) for obs in observations])
        visual, deep = self.model.encode_images(batch)
        layers = torch.stack([visual, *deep], dim=0)
        groups = layers.chunk(len(observations), dim=1)
        return [
            ImageTokens(grid, x)
            for grid, x in zip(batch.grid.split(1), groups, strict=True)
        ]

    def _inputs(
        self, windows: list[Window], images: list[ImageTokens]
    ) -> tuple[Batch, Tensor]:
        """Rebuild the chat, M-RoPE grid and batch-major visual layers without pixel I/O."""
        batch = self.collate(windows, grid=torch.cat([item.grid for item in images]))
        layers = torch.cat([item.layers for item in images], dim=1)
        return batch, layers

    @torch.no_grad()
    def decide(
        self, histories: list[list[Decision]], observations: list[Observation]
    ) -> list[Decision]:
        """Generate each current response and read the action at its final content token."""
        if not histories or len(histories) != len(observations):
            raise ValueError("One history is required per observation")
        if self.eos_ids and len(observations) > 1:
            # Each prefix can now have different visual and action positions.
            return [
                self.decide([past], [obs])[0]
                for past, obs in zip(histories, observations, strict=True)
            ]
        windows = [
            frame_window(
                "camera",
                [d.window for d in past],
                obs,
                self.frames,
                decision_tokens=self.decision_tokens,
                variable_length=bool(self.eos_ids),
            )
            for past, obs in zip(histories, observations, strict=True)
        ]
        if len({len(w.images) for w in windows}) != 1:
            raise ValueError("Batched generation needs equal prefix lengths")
        encoded = self._encode(observations)
        streams = [
            [d.images[-1] for d in past[-(self.frames - 1) :]] + [current]
            for past, current in zip(histories, encoded, strict=True)
        ]
        batch, layers = self._inputs(
            windows, [im for stream in streams for im in stream]
        )
        x = self.model.prepare(batch, (layers[0], list(layers[1:])))
        last = batch.readouts[-1]
        past_count = len(batch.readouts) - 1
        omitted = tuple(range(past_count)) if not self.history_text else ()
        if self.dropout is not None:
            omitted = self.dropout.draw(past_count)
        if omitted:
            x, last = _omit_text(x, batch.readouts, self.decision_tokens, omitted)
        ids, states = self.model.decode(
            x,
            [last],
            self.sampler,
            decision_tokens=self.decision_tokens,
            eos_ids=self.eos_ids,
        )
        # Keep both action interfaces in fp32 even when the frozen LM runs in bf16.
        hidden = states[:, 0].float()
        actions = controls(self.model.head(hidden)).tolist()
        result = []
        for i, tokens in enumerate(ids[:, 0].cpu()):
            windows[i].decisions[-1] = tokens
            proposal = tuple(actions[i])
            result.append(
                Decision(
                    observations[i].frame,
                    windows[i],
                    streams[i],
                    hidden[i],
                    proposal,
                    self.actuator(proposal) if self.actuator is not None else proposal,
                    omitted,
                )
            )
        return result

    def replay(self, decisions: list[Decision]) -> Tensor:
        """Return [B,4] logits, passing gradients through Qwen to prior receipts only.

        Replay discrete tokens generated during collection. Never differentiate
        through argmax, reuse a detached hK, or supply today's expert as a prompt.
        """
        if self.eos_ids:
            raise ValueError("EOS termination is inference only")
        if not self.history_text:
            raise ValueError("Removing history text is inference only")
        if not decisions or any(
            not isinstance(d.window.decisions, Tensor)
            or d.window.decisions.size(-1) != self.decision_tokens
            for d in decisions
        ):
            raise ValueError("Decision width does not match the training camera")
        batch, layers = self._inputs(
            [d.window for d in decisions], [im for d in decisions for im in d.images]
        )
        x = self.model.prepare(batch, (layers[0], list(layers[1:])))
        device = x.embeddings.device
        # Reproduce each recorded omission in mixed-length minibatches without
        # moving receipt embeddings, visual features or native rotary positions.
        for row, decision in enumerate(decisions):
            for turn in decision.omitted_replies:
                if not 0 <= turn < len(decision.window.images) - 1:
                    raise ValueError("Can only omit earlier replies")
                stop = batch.readouts[turn] + 1
                batch.mask[row, stop - self.decision_tokens : stop] = False
        hidden = self.model.hidden(x, batch.mask.to(device))
        ends = torch.tensor(batch.readouts, device=device)[x.valid.sum(1) - 1]
        return self.model.head(
            hidden[torch.arange(len(decisions), device=device), ends].float()
        )


class Driver:
    """Alternate one proposal with one confirmed CARLA receipt for a single reset."""

    def __init__(self, camera: Camera, takeover: list[bool]) -> None:
        """Set a mixing mask selected without consulting the teacher or future frames."""
        self.camera = camera
        self.takeover = takeover
        self.history: list[Decision] = []
        self.pending: Decision | None = None

    def propose(self, obs: Observation) -> Action | None:
        """Always generate from the camera, even on teacher-controlled training ticks."""
        if self.pending is not None or len(self.history) >= len(self.takeover):
            raise RuntimeError("Unexpected observation before receipt or after horizon")
        self.pending = self.camera.decide([self.history], [obs])[0]
        return None if self.takeover[len(self.history)] else self.pending.request

    def confirm(self, executed: Action) -> None:
        """Commit the actual action after generation, including on interventions."""
        if self.pending is None:
            raise RuntimeError("No pending action")
        self.pending.window.actions[-1] = torch.tensor(executed)
        self.history.append(self.pending)
        self.pending = None
