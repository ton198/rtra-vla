"""In-memory multimodal model and camera fixtures shared by VLA and imitation tests."""

import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from rtra_vla.vla.model import DrivingModel
from rtra_vla.vla.windows import Batch


def tiny_model() -> DrivingModel:
    """Exercise native multimodal positions and DeepStack with a tiny vocabulary."""
    torch.manual_seed(5)
    cfg = Qwen3VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rope_scaling": {
                "rope_type": "default",
                "mrope_section": [2, 3, 3],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0],
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    return DrivingModel(
        Qwen3VLForConditionalGeneration(cfg).requires_grad_(False),
        16,
        8,
        [0, 60, 61, 62, 63],
    )


def sample() -> Batch:
    """Return two valid frames and one padded example with native image patches."""
    block = [62, 60, 63, 2] + list(range(3, 13)) + [0]
    ids = torch.tensor([[1] + block * 2, [1] + block + [0] * len(block)])
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[1, 16:] = False
    return Batch(
        ids,
        mask,
        torch.randn(12, 24),
        torch.tensor([[1, 2, 2]] * 3),
        [14, 29],
        torch.tensor([[True, True], [True, False]]),
        torch.tensor([[[0.0, 1, 0, 0], [0, 0, 1, 0]], [[0, 1, 0, 1], [0, 0, 0, 0]]]),
    )


class Tokenizer:
    """Minimal native image formatting for the tiny model."""

    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        """Identify real image boundaries while keeping fixed-width speed fields."""
        if "<|vision_start|>" in text:
            return [62]
        if "<|vision_end|>" in text:
            return [63]
        return [1]
