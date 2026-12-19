"""Validate the optional fixed question with native camera framing and the pinned tokenizer."""

import os
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("carla")
from transformers import AutoProcessor

from rtra_vla.data.schema import home
from rtra_vla.data.tokenization import REVISION, load_student
from rtra_vla.imitation.config import Plan
from rtra_vla.sft.windows import Collator, Window

CONFIG = Path("experiments/101-frozen-driving/steady.toml")


def test_focused_condition() -> None:
    """Only the focused arm receives a question, with the same supervision and budget."""
    focus = Plan.load(CONFIG, "focused", False)
    for variant in ("original", "skill"):
        control = Plan.load(CONFIG, variant, False)
        assert control.schedule == focus.schedule
        assert control.simulation() == focus.simulation()
        assert (
            control.frame_question is None and "frame_question" not in control.camera()
        )
        assert control.sft.prompt != focus.sft.prompt
    assert focus.frame_question == focus.camera()["frame_question"]
    with pytest.raises(ValueError):
        Plan.load(CONFIG.with_name("train.toml"), "focused", False)
    with pytest.raises(ValueError):
        replace(focus.schedule.focus, question="<|im_end|>")


def test_anticipation_changes_only_instructions() -> None:
    """Keep the same driving task, observation window and action learning schedule."""
    baseline = Plan.load(CONFIG, "focused", False)
    candidate = Plan.load(CONFIG.with_name("anticipate.toml"), "focused", False)
    assert candidate.frame_question != baseline.frame_question
    assert candidate.sft.prompt != baseline.sft.prompt
    assert (
        replace(candidate.schedule, focus=baseline.schedule.focus) == baseline.schedule
    )
    assert candidate.simulation() == baseline.simulation()
    assert candidate.camera() == baseline.camera() | {
        "prompt": candidate.sft.prompt,
        "frame_question": candidate.frame_question,
    }


def test_prediction_without_examples() -> None:
    """Only the worked examples may differ between the two prediction prompts."""
    original = Plan.load(CONFIG.with_name("anticipate.toml"), "focused", False)
    candidate = Plan.load(CONFIG.with_name("no_examples.toml"), "focused", False)
    instructions, marker, examples = original.sft.prompt.partition(
        "\n\nStyle examples only."
    )
    assert marker and examples
    assert candidate.sft.prompt == instructions
    assert candidate.camera() == original.camera() | {"prompt": instructions}
    assert (
        replace(candidate.schedule, focus=original.schedule.focus) == original.schedule
    )
    assert candidate.simulation() == original.simulation()


def test_action_first_changes_only_the_question() -> None:
    """Keep the same example-free Skill when asking for the speed decision first."""
    original = Plan.load(CONFIG.with_name("no_examples.toml"), "focused", False)
    candidate = Plan.load(CONFIG.with_name("action_first.toml"), "focused", False)
    assert candidate.frame_question != original.frame_question
    assert candidate.camera() == original.camera() | {
        "frame_question": candidate.frame_question
    }
    assert (
        replace(candidate.schedule, focus=original.schedule.focus) == original.schedule
    )
    assert candidate.simulation() == original.simulation()


@pytest.mark.parametrize(
    "config",
    [
        CONFIG,
        CONFIG.with_name("anticipate.toml"),
        CONFIG.with_name("no_examples.toml"),
        CONFIG.with_name("action_first.toml"),
    ],
)
@pytest.mark.skipif(
    not os.environ.get("RTRA_REAL_TOKENIZER"), reason="requires the pinned processor"
)
def test_focus_framing(config: Path) -> None:
    """Keep the instruction once, a question per image, and exactly ten generated slots."""
    plan = Plan.load(config, "focused", False)
    root = home()
    if config.name in ("no_examples.toml", "action_first.toml"):
        ids = torch.arange(20).reshape(2, 10)
    else:
        student = load_student(root)
        examples = [student.check(x) for x in plan.sft.prompt.splitlines()[-4:]]
        assert all(x.error is None for x in examples)
        ids = torch.tensor([x.ids for x in examples[:2]])
    processor = AutoProcessor.from_pretrained(
        root / "models" / REVISION, local_files_only=True
    )
    collate = Collator(
        processor,
        plan.sft.prompt,
        plan.sft.width,
        plan.sft.height,
        frame_question=plan.frame_question,
    )
    images = [Image.new("RGB", (plan.sft.width, plan.sft.height))] * 2
    batch = collate([Window("focus", 0, images, [1.0, 2.0], ids, torch.zeros(2, 4))])
    text = processor.tokenizer.decode(batch.ids[0])
    assert text.count(plan.frame_question) == 2
    assert text.count(plan.sft.prompt) == 1
    assert text.count("<|vision_end|>" + plan.frame_question + "\nSpeed: ") == 2
    for i, end in enumerate(batch.readouts):
        assert f"{plan.frame_question}\nSpeed: {i + 1:+07.2f} m/s" in text
        assert torch.equal(batch.ids[0, end - 9 : end + 1], ids[i])
        assert batch.ids[0, end + 1] == collate.pad
