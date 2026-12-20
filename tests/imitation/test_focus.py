"""Validate the optional fixed question with native camera framing and the pinned tokenizer."""

import os
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("carla")
from transformers import AutoProcessor, GenerationConfig

from rtra_vla.data.schema import home
from rtra_vla.data.tokenization import REVISION, load_student
from rtra_vla.imitation.config import Plan
from rtra_vla.imitation.policy import Camera, QwenSampler
from rtra_vla.sft.windows import Collator, Window
from tests.qwen import tiny_model

CONFIG = Path("experiments/101-frozen-driving/steady.toml")


def test_focused_condition() -> None:
    """A configured question applies only to the focused arm of the same course."""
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


def test_observations_remove_only_the_frame_question() -> None:
    """Omitting the question drops it from the camera without changing the Skill or course."""
    original = Plan.load(CONFIG.with_name("action_first.toml"), "focused", False)
    current = Plan.load(CONFIG.with_name("observations.toml"), "focused", False)
    expected = original.camera()
    assert expected.pop("frame_question")
    assert current.frame_question is None
    assert current.camera() == expected
    assert replace(original.schedule, focus=current.schedule.focus) == current.schedule
    assert current.simulation() == original.simulation()
    with pytest.raises(ValueError):
        replace(current.schedule.focus, question=" ")


@pytest.mark.parametrize(
    "config",
    [
        CONFIG,
        CONFIG.with_name("anticipate.toml"),
        CONFIG.with_name("no_examples.toml"),
        CONFIG.with_name("action_first.toml"),
        CONFIG.with_name("observations.toml"),
    ],
)
@pytest.mark.skipif(
    not os.environ.get("RTRA_REAL_TOKENIZER"), reason="requires the pinned processor"
)
def test_focus_framing(config: Path) -> None:
    """Check each user turn in full and preserve the ten generated slots per frame."""
    plan = Plan.load(config, "focused", False)
    root = home()
    if config.name not in ("steady.toml", "anticipate.toml"):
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
    assert text.count(plan.sft.prompt) == 1
    question = f"{plan.frame_question}\n" if plan.frame_question else ""
    assert text.count("<|im_start|>user\n<|vision_start|>") == 2
    for i, end in enumerate(batch.readouts):
        assert (
            f"<|vision_end|>{question}Speed: {i + 1:+07.2f} m/s"
            "<|im_end|>\n<|im_start|>assistant\n"
        ) in text
        assert torch.equal(batch.ids[0, end - 9 : end + 1], ids[i])
        assert batch.ids[0, end + 1] == collate.pad


@pytest.mark.skipif(
    not os.environ.get("RTRA_REAL_TOKENIZER"), reason="requires the pinned processor"
)
def test_prediction_first_h32() -> None:
    """Check actual camera inputs and h32 output when replacing only the driving prompt."""
    plan = Plan.load(CONFIG.with_name("sampling.toml"), "focused", False)
    processor = AutoProcessor.from_pretrained(
        home() / "models" / REVISION, local_files_only=True
    )
    model = tiny_model(rank=0)
    config = GenerationConfig.from_pretrained(
        home() / "models" / REVISION, local_files_only=True
    )
    control = Camera(
        model,
        Collator(processor, plan.sft.prompt, plan.sft.width, plan.sft.height),
        plan.sft.frames,
        decision_tokens=plan.schedule.decision_tokens,
        sampler=QwenSampler(config, torch.device("cpu"), plan.schedule.seed),
    )
    text = CONFIG.with_name("prediction_first.txt").read_text().strip()
    candidate = control.with_prompt(text)
    assert candidate.sampler is control.sampler
    assert candidate.model is control.model
    assert candidate.frames == 8 and candidate.history_text
    assert candidate.decision_tokens == 32 and not candidate.eos_ids
    assert candidate.collate.frame_question is None
    assert control.collate.prefix != candidate.collate.prefix
    assert "next second" in text and "0.1 seconds" in text
    assert "token" not in text.lower() and "Do not overthink" not in text
    ids = torch.arange(64).reshape(2, 32)
    image = Image.new("RGB", candidate.collate.size)
    window = Window("drive", 0, [image, image], [4.0, 3.8], ids, torch.zeros(2, 4))
    before = control.collate([window])
    after = candidate.collate([window])
    assert processor.tokenizer.decode(candidate.collate.prefix).count(text) == 1
    assert torch.equal(
        before.ids[:, len(control.collate.prefix) :],
        after.ids[:, len(candidate.collate.prefix) :],
    )
    for step, end in enumerate(after.readouts):
        assert torch.equal(after.ids[0, end - 31 : end + 1], ids[step])


@pytest.mark.skipif(
    not os.environ.get("RTRA_REAL_TOKENIZER"), reason="requires the pinned processor"
)
def test_direct_speed_alignment() -> None:
    """Both formats preserve batched h32 positions across signs and digit boundaries."""
    processor = AutoProcessor.from_pretrained(
        home() / "models" / REVISION, local_files_only=True
    )
    prompt = CONFIG.with_name("direct_forecast.txt").read_text().strip()
    assert "Avoid restating measurements" in prompt and "0.1 seconds" in prompt
    camera = Camera(
        tiny_model(rank=0), Collator(processor, prompt, 64, 64), 8, decision_tokens=32
    )
    plain = camera.with_prompt(prompt, plain_speed=True)
    image = Image.new("RGB", camera.collate.size)
    ids = torch.arange(64).reshape(2, 32)
    windows = [
        Window("drive", 0, [image, image], speeds, ids, torch.zeros(2, 4))
        for speeds in ([7.98, -0.01], [10.0, -100.0], [9.999, 0.0])
    ]
    padded = camera.collate(windows)
    compact = plain.collate(windows)
    assert padded.readouts == compact.readouts
    assert torch.equal(padded.mask, compact.mask)
    for i, w in enumerate(windows):
        old = processor.tokenizer.decode(padded.ids[i])
        new = processor.tokenizer.decode(compact.ids[i])
        for step, end in enumerate(compact.readouts):
            assert f"Speed: {w.speeds[step]:+07.2f} m/s<|im_end|>" in old
            assert f"Speed: {w.speeds[step]:+.2f} m/s" in new
            assert torch.equal(compact.ids[i, end - 31 : end + 1], ids[step])
    with pytest.raises(ValueError, match="Speed exceeds"):
        plain.collate([replace(windows[0], speeds=[999.999, 0.0])])
