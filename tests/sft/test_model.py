"""CPU-only Qwen tests for temporal isolation, trainable paths and autoregressive replay."""

import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("peft")
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from rtra_vla.sft.evaluation import action_metrics
from rtra_vla.sft.model import DrivingModel, controls, losses, normalized
from rtra_vla.sft.windows import Batch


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
        Qwen3VLForConditionalGeneration(cfg), 4, 8, 16, 8, [0, 60, 61, 62, 63]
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
        [],
    )


def test_gradient_paths() -> None:
    """Only adapters, action decoder and past-action inputs can receive gradients."""
    model = tiny_model()
    batch = sample()
    batch.actions.requires_grad_()
    out = model(batch)
    assert out.raw.shape == (3, 4) and out.tokens.shape == (3, 10)
    loss = losses(out, batch.actions[batch.valid].detach())
    loss.sum().backward()
    assert torch.isfinite(loss).all()
    assert batch.actions.grad[0, 0].abs().sum() > 0
    assert not batch.actions.grad[:, 1].any()
    assert not batch.actions.grad[1].any()
    assert model.head[0].weight.grad.abs().sum() > 0
    assert model.project[0].weight.grad.abs().sum() > 0
    assert not any(p.requires_grad for p in model.base.model.visual.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.base.parameters()
    )
    assert all(
        "lora_" in k for k, p in model.base.named_parameters() if p.requires_grad
    )


def test_causal_readout_and_replay() -> None:
    """Kth token affects the action. Current control and future observations cannot."""
    model = tiny_model().eval()
    b = sample()
    original = model(b).raw.detach()
    b.actions[0, 0, 0] = -1
    b.pixels[4:8] *= -1
    torch.testing.assert_close(original[0], model(b).raw[0])
    b.ids[0, 14] = 18
    assert not torch.allclose(original[0], model(b).raw[0])
    generated = model.generate(b)
    assert generated.tokens.shape == (3, 10)
    assert not torch.isin(generated.tokens, model.forbidden).any()
    for t, end in enumerate(b.readouts):
        rows = b.valid[:, t]
        full = torch.zeros(2, 2, 10, dtype=torch.long)
        full[b.valid] = generated.tokens
        b.ids[rows, end - 9 : end + 1] = full[rows, t]
    torch.testing.assert_close(model.generate(b).tokens, generated.tokens)
    torch.testing.assert_close(model(b).raw, generated.raw, atol=1e-5, rtol=1e-4)


def test_control_metrics() -> None:
    """Check control scaling, clip weighting and undefined reverse scores."""
    a = torch.tensor([[0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    assert normalized(a)[0].tolist() == [0.0, -1.0, 1.0, -1.0]
    pred = a.clone()
    pred[2, 1] = 0
    stats = action_metrics(pred, a, ["a", "a", "b"])
    assert stats["normalized_mae"] == pytest.approx(1 / 3)
    assert stats["reverse"]["recall"] is None
    assert controls(torch.zeros(1, 4)).tolist() == [[0.0, 0.5, 0.5, 1.0]]
