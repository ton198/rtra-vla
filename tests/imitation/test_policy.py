"""Check the actual Qwen causal path with tiny weights and in-memory camera frames."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from transformers import GenerationConfig, Qwen2VLImageProcessor

from rtra_vla.imitation.policy import Camera, Driver, QwenSampler
from rtra_vla.rl.online import greedy_readout
from rtra_vla.sft.model import action_losses
from rtra_vla.sft.windows import Collator
from rtra_vla.sim.interface import Observation
from tests.qwen import tiny_model
from tests.sim.test_online import Tokenizer


def camera_fixture() -> Camera:
    """Build a two-frame 4x4 RGB camera and a native adapter-free VLM on CPU."""
    proc = SimpleNamespace(
        tokenizer=Tokenizer(),
        image_processor=Qwen2VLImageProcessor(patch_size=2),
        image_token_id=60,
    )
    return Camera(tiny_model(rank=0), Collator(proc, "drive", 4, 4), 2)


def observation(frame: int) -> Observation:
    """Provide distinct pixels, speed and a stable frame ID."""
    return Observation(Image.new("RGB", (4, 4), (2, 22, frame)), 0.5 * frame, frame)


def test_native_replay() -> None:
    """Match RGB prefill, h10, receipt ordering, gradients, truncation and padding."""
    camera = camera_fixture()
    model = camera.model
    assert not any("lora_" in name for name, _ in model.named_parameters())
    with pytest.raises(ValueError):
        Camera(tiny_model().requires_grad_(False), camera.collate, 2)
    driver = Driver(camera, [True, False, False])
    with pytest.raises(RuntimeError):
        driver.confirm((0, 0, 1, 0))
    assert driver.propose(observation(1)) is None
    with pytest.raises(RuntimeError):
        driver.propose(observation(2))
    receipt = (0.1, 0, 0.6, 0)
    driver.confirm(receipt)
    for frame in (2, 3):
        cmd = driver.propose(observation(frame))
        assert cmd is not None
        driver.confirm((0, 0.25, 0, 0))
    _first, second, last = driver.history
    assert last.window.start == 1
    assert second.window.actions[0].tolist() == pytest.approx(receipt)
    assert torch.equal(last.window.decisions[0], second.window.decisions[1])
    for step in driver.history:
        readout = greedy_readout(model, camera.collate, step.window)
        assert readout.tokens.shape == (10,)
        assert torch.equal(readout.tokens, step.window.decisions[-1])
        torch.testing.assert_close(step.hidden, readout.hidden)
        assert step.proposal == pytest.approx(readout.action)
    expected = model.head(torch.stack([d.hidden for d in driver.history]))
    second.window.actions[-1].fill_(0.75)
    for step in driver.history:
        step.window.actions.requires_grad_()
    predicted = camera.replay(driver.history)
    torch.testing.assert_close(predicted, expected, atol=1e-5, rtol=1e-4)
    action_losses(predicted, torch.zeros_like(predicted)).sum().backward()
    assert all(p.grad is None and not p.requires_grad for p in model.base.parameters())
    assert all(
        p.grad.abs().sum() > 0
        for p in (
            *model.head.parameters(),
            *model.project.parameters(),
            model.action_type,
        )
    )
    for step in driver.history:
        assert not step.window.actions.grad[-1].any()
    assert second.window.actions.grad[0].abs().sum() > 0


def test_batched_decisions() -> None:
    """Batch equally long teacher histories without mixing image positions or actions."""
    camera = camera_fixture()
    obs = [observation(2), observation(14)]
    streams = [[], []]
    for step in range(3):
        rows = camera.decide(streams, obs)
        for history, item, image in zip(streams, rows, obs, strict=True):
            reference = camera.decide([history], [image])[0]
            torch.testing.assert_close(item.hidden, reference.hidden)
            assert item.proposal == pytest.approx(reference.proposal, abs=1e-5)
            item.window.actions[-1, 1] = step / 3
            history.append(item)
    with pytest.raises(ValueError):
        camera.decide([[], streams[0]], obs)


def test_snapshot_sampling() -> None:
    """Validate filtering order, private RNG, masked tokens and h32 history replay."""
    cfg = GenerationConfig(do_sample=True, temperature=0.7, top_k=20, top_p=0.8)
    device = torch.device("cpu")
    logits = torch.zeros(512, 24)
    logits[:, 0] = -torch.inf
    logits[:, 1:] = -torch.arange(23).float() / 20
    original = logits.clone()
    state = torch.random.get_rng_state()
    sampled = QwenSampler(cfg, device, 42)(logits)
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.equal(original, logits)
    assert sampled.shape == (512, 1) and sampled.dtype == torch.long
    # Top-k excludes the last three, then top-p keeps the shortest prefix reaching 0.8.
    probs = (logits[0, 1:21] / 0.7).softmax(-1)
    count = int((probs.cumsum(0) < 0.8).sum()) + 1
    assert set(sampled.flatten().tolist()) == set(range(1, count + 1))
    assert torch.equal(sampled, QwenSampler(cfg, device, 42)(logits))
    assert not torch.equal(sampled, QwenSampler(cfg, device, 43)(logits))
    with pytest.raises(ValueError, match="single-path"):
        QwenSampler(GenerationConfig(do_sample=False), device, 42)

    camera = replace(camera_fixture(), decision_tokens=32)
    stream = replace(camera, sampler=QwenSampler(cfg, device, 42))
    first = stream.decide([[]], [observation(1)])[0]
    greedy = camera.decide([[]], [observation(1)])[0]
    assert not torch.equal(first.window.decisions, greedy.window.decisions)
    first.window.actions[-1] = torch.tensor([0, 0.2, 0, 0])
    second = stream.decide([[first]], [observation(2)])[0]
    ids = second.window.decisions
    assert ids.shape == (2, 32) and torch.equal(ids[0], first.window.decisions[0])
    assert not torch.isin(ids, stream.model.forbidden.cpu()).any()
    torch.testing.assert_close(
        stream.replay([second])[0], stream.model.head(second.hidden)
    )


def test_natural_response_history() -> None:
    """Keep only real text before each action and read the final content state before EOS."""
    camera = camera_fixture()
    camera.model.base.generation_config.eos_token_id = [62, 63]
    tokens = iter([11, 12, 62, 13, 63, 14, 15, 16, 17])

    def choose(scores: torch.Tensor) -> torch.Tensor:
        """Supply known text and termination IDs after checking the reserved token mask."""
        token = next(tokens)
        assert scores[0, token].isfinite() and scores[0, 60].isneginf()
        if token in (11, 13, 14):
            assert scores[0, 62].isneginf()
        return torch.tensor([[token]])

    natural = replace(camera.natural_response("drive", 4), sampler=choose)
    driver = Driver(natural, [False] * 3)
    for frame, expected in enumerate(([11, 12], [13], [14, 15, 16, 17]), 1):
        driver.propose(observation(frame))
        driver.confirm((0, 0.2, 0, 0))
        last = driver.history[-1]
        assert last.window.decisions[-1].tolist() == expected
        batch = natural.collate([last.window])
        state = natural.model.hidden(natural.model.prepare(batch))
        torch.testing.assert_close(
            last.hidden, state[0, batch.readouts[-1]], atol=1e-5, rtol=1e-4
        )
    assert driver.history[1].window.decisions[0].tolist() == [11, 12]
    assert last.window.decisions[0].tolist() == [13]
    assert last.window.actions[0, 1].item() == pytest.approx(0.2)
    with pytest.raises(ValueError, match="inference only"):
        natural.replay(driver.history)
    with pytest.raises(ValueError, match="nonempty"):
        camera.natural_response("", 32)
