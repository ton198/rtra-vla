"""Read published clips and assemble aligned CPU batches. The VLM handles embeddings."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from transformers import Qwen3VLProcessor

from rtra_vla.data.export import training_arrays
from rtra_vla.data.schema import ACTION_ORDER, Layout
from rtra_vla.data.storage import read
from rtra_vla.data.tokenization import BUDGET, MODEL, REVISION, SHA256


@dataclass(frozen=True)
class Window:
    """T aligned frames. Variable-length responses are collated one window at a time."""

    clip: str
    start: int
    images: list[Path | Image.Image]
    speeds: list[float]
    decisions: Tensor | list[Tensor]  # long [T,K] or a list of long [K_t]
    actions: Tensor  # float32 [T, 4], original control range


def split_windows(
    root: Path, datasets: list[str], frames: int, seed: int, validation_clips: int
) -> tuple[list[Window], list[Window]]:
    """Split by seeded clip hash before flattening windows, retaining every tail."""
    clips = {}
    pin = {"model": MODEL, "revision": REVISION, "sha256": SHA256, "budget": BUDGET}
    for version in datasets:
        folder = Layout(root, version).dataset
        manifest = {m["clip_id"]: m for m in read(folder / "manifest.jsonl")}
        for clip in read(folder / "accepted.jsonl"):
            name = clip["clip_id"]
            meta = manifest[name]
            if (
                name in clips
                or meta["tokenizer"] != pin
                or tuple(meta["action_order"]) != ACTION_ORDER
            ):
                raise ValueError(
                    f"Duplicate clip or incompatible release: {version}/{name}"
                )
            arrays = training_arrays(clip)
            ids = [int(f["frame_id"]) for f in clip["frames"]]
            if not ids or ids != list(range(ids[0], ids[0] + len(ids))):
                raise ValueError(f"Non-contiguous clip: {name}")
            clips[name] = []
            for i in range(0, len(ids), frames):
                part = slice(i, i + frames)
                clips[name].append(
                    Window(
                        name,
                        ids[i],
                        [folder / p for p in arrays["rgb_front"][part]],
                        arrays["speed_mps"][part].tolist(),
                        torch.from_numpy(arrays["decision_ids"][part]),
                        torch.from_numpy(arrays["action"][part]),
                    )
                )
    names = sorted(clips, key=lambda n: sha256(f"{seed}:{n}".encode()).digest())
    if not 0 < validation_clips < len(names):
        raise ValueError("Need nonempty train and validation sets")
    return (
        [w for n in names[validation_clips:] for w in clips[n]],
        [w for n in names[:validation_clips] for w in clips[n]],
    )


@dataclass(frozen=True)
class WindowInfo:
    """Only scalar metadata crosses worker queues alongside the collated tensors."""

    clip: str
    start: int
    length: int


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
    windows: list[WindowInfo]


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
            # Sending the original dataset tensors retains shared FDs for the whole epoch.
            [WindowInfo(w.clip, w.start, len(w.images)) for w in windows],
        )
