"""Assemble causal RGB, speed, text and executed-action windows for Qwen."""

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from transformers import Qwen3VLProcessor

from rtra_vla.data.tokenization import BUDGET
from rtra_vla.sim.interface import Observation


@dataclass(frozen=True)
class Window:
    """T aligned frames. Variable-length responses are collated one window at a time."""

    clip: str
    start: int
    images: list[Path | Image.Image]
    speeds: list[float]
    decisions: Tensor | list[Tensor]  # long [T,K] or a list of long [K_t]
    actions: Tensor  # float32 [T, 4], original control range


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


@dataclass
class Batch:
    """Padded CPU sequences. readouts[t] is the position of decision token K."""

    ids: Tensor  # long [B,L]
    mask: Tensor  # bool [B,L]
    pixels: (
        Tensor | None
    )  # absent for cached vision, otherwise float [patches, channels * temporal_patch * patch**2]
    grid: Tensor  # long [images,3]
    readouts: list[int]
    valid: Tensor  # bool [B,T]
    actions: Tensor  # float [B,T,4]


def validate_question(text: str) -> None:
    """Disallow empty queries and reserved chat delimiters in static camera questions."""
    if not isinstance(text, str) or not text.strip() or "<|" in text:
        raise ValueError("Frame question must be nonempty plain text")


class Collator:
    """Keep the system turn once, with equal-length observation fields across frames."""

    def __init__(
        self,
        processor: Qwen3VLProcessor,
        prompt: str,
        width: int,
        height: int,
        *,
        frame_question: str | None = None,
        plain_speed: bool = False,
    ) -> None:
        """Use the pinned Qwen chat format and reserve one nonvisual ID for action slots."""
        self.processor = processor
        self.size = (width, height)
        self.prefix = self._encode(f"<|im_start|>system\n{prompt}<|im_end|>\n")
        image = processor.image_processor
        count = width * height // (image.merge_size * image.patch_size) ** 2
        self.image_ids = (
            self._encode("<|im_start|>user\n<|vision_start|>")
            + [processor.image_token_id] * count
            + self._encode("<|vision_end|>")
        )
        self.plain_speed = plain_speed
        self.frame_question = frame_question
        if frame_question is not None:
            validate_question(frame_question)
            self.image_ids.extend(self._encode(frame_question + "\n"))
        self.assistant_start = self._encode("<|im_end|>\n<|im_start|>assistant\n")
        self.end = self._encode("<|im_end|>\n")
        self.pad = processor.tokenizer.pad_token_id

    def _encode(self, text: str) -> list[int]:
        """Tokenize formatting and speed only, preserving published decision boundaries."""
        return self.processor.tokenizer.encode(text, add_special_tokens=False)

    def _speed_ids(self, speed: float) -> list[int]:
        """Keep the pinned tokenizer's fixed width even when dropping leading zeros."""
        if not self.plain_speed:
            return self._encode(f"Speed: {speed:+07.2f} m/s")
        value = f"{speed:+.2f}"
        if len(value) > 7:
            raise ValueError("Speed exceeds the signed three-digit observation field")
        # Qwen encodes digits individually but merges adjacent whitespace in text.
        return self._encode(f"Speed: {value} m/s") + self._encode(" ") * (
            7 - len(value)
        )

    def __call__(self, windows: list[Window], *, grid: Tensor | None = None) -> Batch:
        """Pad only the tail. A cached CPU grid [images,3] skips image preprocessing."""
        if len(windows) > 1 and any(isinstance(w.decisions, list) for w in windows):
            raise ValueError("Variable-length decisions require a single window")
        steps = max(len(w.images) for w in windows)
        images = []
        rows = []
        actions = torch.zeros(len(windows), steps, 4)
        valid = torch.zeros(len(windows), steps, dtype=torch.bool)
        readouts = []
        for i, w in enumerate(windows):
            row = self.prefix.copy()
            for t, path in enumerate(w.images):
                if grid is None:
                    if isinstance(path, Image.Image):
                        image = path.convert("RGB")
                    else:
                        with Image.open(path) as im:
                            image = im.convert("RGB")
                    images.append(image.resize(self.size, Image.Resampling.BICUBIC))
                row.extend(self.image_ids)
                row.extend(self._speed_ids(w.speeds[t]))
                row.extend(self.assistant_start)
                row.extend(w.decisions[t].tolist())
                if len(readouts) == t:
                    readouts.append(len(row) - 1)
                elif readouts[t] != len(row) - 1:
                    raise ValueError(f"Unexpected speed field length in {path}")
                row.append(self.pad)
                row.extend(self.end)
                valid[i, t] = True
                actions[i, t] = w.actions[t]
            rows.append(torch.tensor(row))
        ids = torch.nn.utils.rnn.pad_sequence(
            rows, batch_first=True, padding_value=self.pad
        )
        mask = (
            torch.arange(ids.size(1))[None, :]
            < torch.tensor([len(row) for row in rows])[:, None]
        )
        pixels = None
        if grid is None:
            vision = self.processor.image_processor(
                images=images, do_resize=False, return_tensors="pt"
            )
            pixels, grid = vision.pixel_values, vision.image_grid_thw
        elif grid.shape != (sum(len(w.images) for w in windows), 3):
            raise ValueError("One cached image grid required per valid frame")
        return Batch(
            ids,
            mask,
            pixels,
            grid,
            readouts,
            valid,
            actions,
        )
