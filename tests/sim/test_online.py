"""Verify closed-loop temporal alignment and credit with a tiny CPU VLM and scripted receipts."""

import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from transformers import Qwen2VLImageProcessor

from rtra_vla.data.schema import Action
from rtra_vla.rl.config import Settings
from rtra_vla.rl.online import credit, driving_reward, episode, learn
from rtra_vla.rl.training import configure
from rtra_vla.sft.windows import Collator
from rtra_vla.sim.interface import Observation, Transition
from tests.qwen import tiny_model


class Receipts:
    """Force different executed controls, then terminate on the third tick."""

    def reset(self, seed: int) -> Observation:
        """Supply a known first observation with no previous control."""
        self.ticks = 0
        return Observation(Image.new("RGB", (4, 4)), 0.0, 0)

    def step(self, command: Action) -> Transition:
        """Echo the commanded speed as progress while limiting steering on the server."""
        self.ticks += 1
        if self.ticks > 3:
            raise RuntimeError("Extra tick after collision")
        receipt = (0.5, command[1], command[2], 0.0)
        obs = Observation(
            Image.new("RGB", (4, 4), (self.ticks, 2, 3)), float(self.ticks), self.ticks
        )
        return Transition(obs, receipt, command[1], 0.0, self.ticks == 3, False, None)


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


def test_closed_loop_gradients() -> None:
    """One decision per tick, only executed history, rolling truncation and joint learning."""
    proc = SimpleNamespace(
        tokenizer=Tokenizer(),
        image_processor=Qwen2VLImageProcessor(patch_size=2),
        image_token_id=60,
    )
    collate = Collator(proc, "drive", 4, 4)
    cfg = replace(
        Settings.load(Path("experiments/003-continuous-rl/train.toml"), 0.95),
        trajectories=2,
    )
    model = tiny_model()
    opt = configure(model, cfg)
    ref = copy.deepcopy(model).requires_grad_(False)
    world = Receipts()
    paths = [episode(world, model, collate, 7, 2, 6, cfg) for _ in range(2)]
    for path in paths:
        assert len(path) == 3
        assert path[0].window.speeds == [0.0]
        assert path[-1].window.speeds == [1.0, 2.0]
        assert path[-1].window.decisions.shape == (2, 10)
        assert torch.equal(path[-1].window.decisions[0], path[1].window.decisions[-1])
        assert path[-1].window.actions[0, 0] == 0.5
        assert path[1].command[0] != 0.5
    stats = learn(model, ref, opt, collate, paths, cfg, 1.0)
    first = stats["epochs"][0]
    assert first["lora_grad"] > 0 and first["head_grad"] > 0
    assert first["text_kl"] == pytest.approx(0, abs=1e-6)
    assert stats["text_logp_cache_mae"] < 1e-5 and stats["action_logp_cache_mae"] < 1e-5
    assert any(
        not torch.equal(p, q)
        for p, q in zip(model.parameters(), ref.parameters(), strict=True)
    )
    greedy = episode(world, model, collate, 7, 2, 1, None)
    with pytest.raises(ValueError):
        learn(model, ref, opt, collate, [greedy, greedy], cfg, 1.0)


def test_future_credit() -> None:
    """A later collision penalizes the earlier command and no padded action contributes."""
    adv = credit([[1, 1, -12], [1, 1, 1, 1]], 0.95, 1e-6, torch.device("cpu"))
    assert adv.text.shape == (7, 1) and adv.action.shape == (7, 1, 1)
    assert adv.text[0] < 0 and adv.action[0] < 0 and adv.action[-1] == 0
    assert adv.action_count == adv.text_count == 6
    assert credit([[1], [1]], 0.95, 1e-6, torch.device("cpu")).text_count == 0


def test_reward() -> None:
    """Distinguish clear progress from tailgating, collision and departure."""
    obs = Observation(Image.new("RGB", (4, 4)), 5, 0)
    step = Transition(obs, (0.0, 0.5, 0.0, 0.0), 0.5, 0.0, False, False, None)
    assert driving_reward(step) > 0
    for hazard in [
        replace(step, clearance_m=1),
        replace(step, collision=True),
        replace(step, offroad=True),
    ]:
        assert driving_reward(hazard) < 0


def test_scene_validation(tmp_path: Path) -> None:
    """An obstacle on the same starting route cannot count as held-out validation."""
    pytest.importorskip("carla")
    from rtra_vla.rl.carla_experiment import Pilot

    src = Path("experiments/004-closed-loop/train.toml")
    pilot = Pilot.load(src)
    assert pilot.trajectories >= 2
    invalid = tmp_path / "leak.toml"
    invalid.write_text(src.read_text().replace("[12, 13, 14, 15]", "[1]"))
    with pytest.raises(ValueError, match="held out"):
        Pilot.load(invalid)
