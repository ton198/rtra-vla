"""Load the pinned native Qwen snapshot and identify reserved token IDs."""

from pathlib import Path

import torch
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)

from rtra_vla.data.sources import sha256
from rtra_vla.data.tokenization import SHA256

from .config import ModelConfig
from .model import DrivingModel


def load_model(path: Path, cfg: ModelConfig) -> tuple[DrivingModel, Qwen3VLProcessor]:
    """Load on CPU and exclude reserved IDs. The caller selects device and training scope."""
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
    model = DrivingModel(base, cfg.head_width, cfg.embedding_width, forbidden)
    return model, processor
