"""Tiny CPU Qwen tests covering branched decoding, optimizer state and paired diagnostics."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from rtra_vla.rl.config import Settings
from rtra_vla.rl.evaluation import compare, paired_gain
from rtra_vla.rl.policy import ActionPolicy
from rtra_vla.rl.rollout import replay, rollout
from rtra_vla.rl.training import checkpoint, configure, resume, update, window_indices
from rtra_vla.sft.windows import Batch
from tests.sft.test_model import sample, tiny_model


def config() -> Settings:
    """Exercise an uneven final trajectory microbatch using the committed configuration."""
    return replace(
        Settings.load(Path("experiments/003-continuous-rl/train.toml"), 0.9),
        trajectories=3,
        microbatch=4,
    )


def dense() -> Batch:
    """Build two different three-frame windows with one DeepStack feature per frame."""
    b = sample()
    ids = torch.cat([b.ids[:1], b.ids[:1, 1:16]], 1).repeat(2, 1)
    return Batch(
        ids,
        torch.ones_like(ids, dtype=torch.bool),
        torch.randn(24, 24),
        b.grid.repeat(2, 1),
        [14, 29, 44],
        torch.ones(2, 3, dtype=torch.bool),
        torch.cat([b.actions, b.actions[:, :1]], 1),
        [],
    )


def test_rollout() -> None:
    """Verify joint likelihoods, isolation from current targets and distinct branch histories."""
    model = tiny_model().eval()
    cfg = config()
    b = dense()
    torch.manual_seed(19)
    data = rollout(model, b, cfg)
    assert data.old.tokens.shape == (6, 3, 10) and data.actions.shape == (6, 3, 4, 4)
    assert not torch.isin(data.old.tokens, model.forbidden).any()
    assert len(data.old.tokens[:3, 0].unique(dim=0)) == 3
    pred = replay(model, data, slice(None), cfg)
    lp = pred.text.gather(-1, data.old.tokens.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(lp, data.old.text_logp, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        ActionPolicy(pred.raw, cfg.sigma).log_prob(data.old.latent),
        data.old.action_logp,
        atol=1e-5,
        rtol=1e-5,
    )
    b.actions[0, 0, 0] = -1
    b.pixels[4:12].zero_()
    b.ids[:, 5:15] = 17
    torch.manual_seed(19)
    changed = rollout(model, b, cfg)
    for k in ("tokens", "text_logp", "action_logp", "latent"):
        torch.testing.assert_close(
            getattr(data.old, k)[:, 0], getattr(changed.old, k)[:, 0]
        )
    with pytest.raises(ValueError):
        rollout(model, sample(), cfg)


def test_update_resume(tmp_path: Path) -> None:
    """Check unit initial ratios, gradient paths and exact next-update replay from disk."""
    model = tiny_model()
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    b, cfg = dense(), config()
    opt = configure(model, cfg)
    stats = update(model, ref, opt, b, cfg, 1.0)
    first = stats["epochs"][0]
    assert first["lora_grad"] > 0 and first["head_grad"] > 0
    for key in (
        "text_kl",
        "action_kl",
        "text_ratio_abs_error",
        "action_ratio_abs_error",
    ):
        assert abs(first[key]) < 1e-6
    for (name, p), q in zip(model.named_parameters(), ref.parameters(), strict=True):
        assert not q.requires_grad and q.grad is None
        assert p.requires_grad == ("lora_" in name or name.startswith("head."))
        if not p.requires_grad:
            assert torch.equal(p, q) and p.grad is None
    path = tmp_path / "state.pt"
    checkpoint(path, model, opt, {"gamma": cfg.gamma}, [stats])
    update(model, ref, opt, b, cfg, 1.0)
    restored = tiny_model()
    alt = configure(restored, cfg)
    with pytest.raises(ValueError):
        resume(path, restored, alt, {"gamma": 0})
    assert resume(path, restored, alt, {"gamma": cfg.gamma}) == [stats]
    update(restored, ref, alt, b, cfg, 1.0)
    for a, z in zip(model.parameters(), restored.parameters(), strict=True):
        assert torch.equal(a, z)


def test_diagnostics() -> None:
    """Equal models agree across text and head swaps, including padded examples."""
    model = tiny_model().eval()
    for batch in [sample(), dense()]:
        pred, ids = compare(model, model, batch, torch.Generator().manual_seed(42))
        assert torch.equal(ids["sft"], ids["rl"])
        for key in [
            "rl_sft",
            "sft_rl",
            "sft_sft",
            "rl_hidden_sft_head",
            "sft_hidden_rl_head",
        ]:
            torch.testing.assert_close(pred[key], pred["rl_rl"])
        assert torch.equal(pred["no_history"][0], pred["rl_rl"][0])
        assert torch.equal(pred["shuffled"][:2], pred["rl_rl"][:2])
    assert not torch.equal(pred["no_history"][2], pred["rl_rl"][2])
    a, b = {"by_clip": {"a": 2, "b": 3}}, {"by_clip": {"b": 2, "a": 1}}
    assert paired_gain(a, b, 42)["ci95"] == [1, 1]


def test_schedule() -> None:
    """Both discounts take the same distinct windows independent of stochastic draws."""
    idx = window_indices(100, 8, 42, 5)
    torch.rand(7)
    assert len(set(idx)) == 8 and idx == window_indices(100, 8, 42, 5)
    for k, v in [
        ("gamma", 1.1),
        ("trajectories", 1),
        ("top_p", 0.8),
        ("sigma", [0.0] * 3),
    ]:
        with pytest.raises(ValueError):
            replace(config(), **{k: v})


def test_multi_patch_replay() -> None:
    """Repeated temporal image positions must not split the causal attention sequence."""
    model = tiny_model().eval()
    b = dense()
    block = [62, 60, 60, 63, 2] + list(range(3, 13)) + [0]
    b.ids = torch.tensor([[1] + block * 3] * 2)
    b.mask = torch.ones_like(b.ids, dtype=torch.bool)
    b.grid[:, 2] = 4
    b.pixels = torch.randn(48, 24)
    b.readouts = [15, 31, 47]
    cfg = config()
    data = rollout(model, b, cfg)
    pred = replay(model, data, slice(None), cfg)
    sampled = pred.text.gather(-1, data.old.tokens.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(sampled, data.old.text_logp, atol=1e-5, rtol=1e-5)
