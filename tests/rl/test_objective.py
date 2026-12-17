"""CPU checks for physical action likelihoods, temporal credit and clipped losses."""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from rtra_vla.rl.objective import advantages, surrogate
from rtra_vla.rl.policy import ActionPolicy
from rtra_vla.rl.reward import returns, rewards


def test_action_density() -> None:
    """Check the inverse transform, reverse mass, analytic KL and saturation stability."""
    torch.manual_seed(23)
    raw = torch.tensor([[0.1, 0.2, -0.3, 0.0], [45, -45, 45, 25]])
    sigma = [0.1, 0.2, 0.2]
    p = ActionPolicy(raw, sigma)
    s = p.sample(512)
    a = s.actions
    assert (a[..., 0].abs() <= 1).all() and (
        (a[..., 1:] >= 0) & (a[..., 1:] <= 1)
    ).all()
    assert torch.equal(a[..., 3], a[..., 3].round()) and torch.isfinite(s.logp).all()
    z = s.latent[0, :, :3]
    normal = torch.distributions.Normal(raw[0, :3], torch.tensor(sigma))
    expected = (normal.log_prob(z) - torch.log1p(-z.tanh().square())).sum(
        -1
    ) + math.log(2)
    torch.testing.assert_close(s.logp[0], expected)
    torch.testing.assert_close(p.divergence(p), torch.zeros(2))
    assert (p.divergence(ActionPolicy(raw + 1, sigma)) > 0).all()


def test_rewards_and_advantages() -> None:
    """Future changes affect early reasoning only with discount and never early actions."""
    a = torch.tensor([[[[[0.0, 1, 1, 1]]]]], requires_grad=True)
    r = rewards(a, torch.zeros(1, 1, 4), 0.1)
    assert r.item() == pytest.approx(-4 / 3 - 0.1) and not r.requires_grad
    scores = torch.tensor(
        [[[[0.0, 1.0], [0.0, 0.0]], [[0.0, 1.0], [1.0, 1.0]]]], requires_grad=True
    )
    torch.testing.assert_close(returns(scores, 0), scores.mean(-1))
    assert returns(scores, 0.9)[0, 1, 0].item() == pytest.approx(1.4)
    now, later = [advantages(scores, g, 1e-6) for g in (0, 0.9)]
    assert not now.text[:, 0].any() and later.text[1, 0] > 0
    assert now.text_count == 2 and now.action_count == 4
    torch.testing.assert_close(now.action, later.action)
    assert not later.text.requires_grad and not later.action.requires_grad
    assert surrogate(
        torch.tensor([2.0, 0.5]).log(), torch.tensor([1.0, -1.0]), 0.2
    ).item() == pytest.approx(-0.4)
