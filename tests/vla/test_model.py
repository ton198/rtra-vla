"""CPU-only Qwen tests for temporal isolation, trainable paths and autoregressive replay."""

import pytest

torch = pytest.importorskip("torch")

from rtra_vla.vla.metrics import action_metrics
from rtra_vla.vla.model import action_losses, controls, normalized
from tests.qwen import sample, tiny_model


def test_gradient_paths() -> None:
    """A frozen backbone still passes action loss gradients to the earlier receipt."""
    model = tiny_model()
    batch = sample()
    batch.actions.requires_grad_()
    inputs = model.prepare(batch)
    hidden = model.hidden(inputs, batch.mask)
    raw = model.head(hidden[:, batch.readouts][batch.valid])
    assert raw.shape == (3, 4)
    loss = action_losses(raw, batch.actions[batch.valid].detach())
    loss.sum().backward()
    assert torch.isfinite(loss).all()
    assert batch.actions.grad[0, 0].abs().sum() > 0
    assert not batch.actions.grad[:, 1].any()
    assert not batch.actions.grad[1].any()
    assert all(p.grad is None for p in model.base.parameters())
    assert model.head[0].weight.grad.abs().sum() > 0
    assert model.project[0].weight.grad.abs().sum() > 0


def test_causal_replay() -> None:
    """Verify the readout sees the last token but no future pixels or current action."""
    model = tiny_model().eval()
    b = sample()
    original = model.hidden(model.prepare(b), b.mask)[0, b.readouts[0]]
    b.actions[0, 0, 0] = -1
    b.pixels[4:8] *= -1
    torch.testing.assert_close(
        original, model.hidden(model.prepare(b), b.mask)[0, b.readouts[0]]
    )
    b.ids[0, 14] = 18
    assert not torch.allclose(
        original, model.hidden(model.prepare(b), b.mask)[0, b.readouts[0]]
    )
    tokens, states = model.decode(model.prepare(b), b.readouts)
    assert tokens.shape == (2, 2, 10)
    assert not torch.isin(tokens, model.forbidden).any()
    for t, end in enumerate(b.readouts):
        rows = b.valid[:, t]
        b.ids[rows, end - 9 : end + 1] = tokens[rows, t]
    replay = model.hidden(model.prepare(b), b.mask)[:, b.readouts]
    torch.testing.assert_close(replay[b.valid], states[b.valid], atol=1e-5, rtol=1e-4)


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
