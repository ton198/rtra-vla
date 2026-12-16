"""Small local archive and annotation tests. The pinned tokenizer test is opt-in."""

import gzip
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers

from rtra_vla.data.actions import ReverseAction, decode
from rtra_vla.data.annotation import create_tasks, process
from rtra_vla.data.bench2drive import prepare_clip
from rtra_vla.data.schema import Layout, Settings, home
from rtra_vla.data.storage import lines, read
from rtra_vla.data.tokenization import Student, load_student


@pytest.mark.parametrize("index", [-1, True, 6.3, 39, float("nan"), float("inf"), "1"])
def test_bad_action(index: object) -> None:
    """Invalid indices must never wrap, truncate or silently coerce."""
    with pytest.raises(ValueError):
        decode(index)


def test_actions() -> None:
    """Check steering order and boundaries of all forward groups and reverse."""
    assert decode(0) == (0, 0, 1)
    assert decode(6.0) == (0.1, 0.7, 0)
    assert decode(10) == (-0.7, 0.3, 0)
    assert decode(20) == (0.7, 0.3, 0)
    assert decode(21) == (-1, 0, 0)
    assert decode(25) == (0, 1, 0)
    assert decode(29) == (1, 0, 0)
    for index in range(30, 39):
        with pytest.raises(ReverseAction):
            decode(index)


def archive(path: Path, fault: str) -> None:
    """Write tiny out-of-order streams including the two known boundary cases."""
    image = io.BytesIO()
    Image.new("RGB", (16, 9)).save(image, format="JPEG")
    with tarfile.open(path, "w:gz") as tar:

        def put(name: str, content: bytes) -> None:
            """Add one byte string in the expected archive namespace."""
            member = tarfile.TarInfo("./sample/" + name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))

        for n in (3, 1, 0, 2):
            speed = float("nan") if fault == "speed" else -0.01
            put(
                f"anno/{n:05d}.json.gz",
                gzip.compress(
                    json.dumps(
                        {"speed": speed, "steer": 0, "throttle": 0, "brake": 1}
                    ).encode()
                ),
            )
            put(
                f"camera/rgb_front/{n:05d}.jpg",
                b"bad" if fault == "jpeg" else image.getvalue(),
            )
            if n == 1 and fault == "missing":
                continue
            buffer = io.BytesIO()
            np.savez(buffer, np.array([99, 30 if fault == "reverse" else 5 + n]))
            put(f"expert_assessment/{n - 1:05d}.npz", buffer.getvalue())
            if n == 1 and fault == "duplicate":
                put("expert_assessment/00000.npz", buffer.getvalue())


@pytest.mark.parametrize("fault", ["missing", "duplicate", "jpeg", "speed", "reverse"])
def test_quarantine(tmp_path: Path, fault: str) -> None:
    """A bad record prevents any paired images from being published."""
    path = tmp_path / "archive.tar.gz"
    archive(path, fault)
    with pytest.raises(ValueError):
        prepare_clip(path, tmp_path / "images", "sample")
    assert not (tmp_path / "images").exists()


def test_pairing(tmp_path: Path) -> None:
    """Preserve signed near-zero speeds, same-frame indices and differences."""
    path = tmp_path / "archive.tar.gz"
    archive(path, "")
    result, info = prepare_clip(path, tmp_path / "images", "sample")
    assert [f.expert_action_index for f in result.frames] == [6, 7, 8]
    assert result.frames[0].speed_mps == -0.01
    assert [r["frame_id"] for r in info["excluded"]] == ["-0001", "00003"]
    assert len(info["control_differences"]) == 3


@pytest.fixture
def student() -> Student:
    """Supply a deterministic local tokenizer for protocol tests only."""
    backend = Tokenizer(models.WordLevel({"x": 0}))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens(["<bad>"])
    return Student(backend)


@pytest.fixture
def layout(tmp_path: Path) -> Layout:
    """Create three frames over two pages using a temporary storage root."""
    run = Layout(tmp_path, "unit")
    images = run.processed / "images"
    images.mkdir(parents=True)
    frames = []
    for n in range(3):
        name = f"{n}.jpg"
        Image.new("RGB", (16, 9)).save(images / name)
        frames.append(
            {
                "frame_id": f"{n:05d}",
                "rgb_front": name,
                "speed_mps": 0,
                "action": [0, 0, 1],
                "expert_action_index": 0,
            }
        )
    lines(run.processed / "prepared.jsonl", [{"clip_id": "sample", "frames": frames}])
    create_tasks(run, Settings(10, 2, 3))
    return run


def response(*pairs: tuple[int, int]) -> str:
    """Serialize test decisions of a prescribed length without a network dependency."""
    return json.dumps(
        {
            "labels": [
                {"frame_id": f"{n:05d}", "decision": "x " * length}
                for n, length in pairs
            ]
        }
    )


def test_resume(layout: Layout, student: Student) -> None:
    """Preview, lock by ID, resume after interruption and complete a short last page."""
    task = layout.tasks / "sample"
    raw = response((1, 9), (0, 10))
    assert process(task, student, raw, preview=True)["errors"][0]["length"] == 9
    assert process(task, student)["locked"] == 0
    result = process(task, student, raw)
    assert result["requested"] == ["00001"]
    assert result["feedback"][0]["neighbors"][0]["frame_id"] == "00000"
    create_tasks(layout, Settings(10, 2, 3))
    assert process(task, student) == result
    assert process(task, student, response((1, 10)))["page"] == 1
    assert process(task, student, response((2, 10)))["status"] == "complete"
    assert len(read(task / "labels.jsonl")) == 3
    with pytest.raises(ValueError):
        process(task, student, raw)


def test_retry_limit(layout: Layout, student: Student) -> None:
    """Malformed, duplicate and locked submissions consume attempts without overwrites."""
    task = layout.tasks / "sample"
    for raw in (response((0, 10)), "bad", response((1, 10), (1, 10)), response((0, 9))):
        result = process(task, student, raw)
    assert result["exhausted"] == ["00001"]
    assert len(read(task / "labels.jsonl")) == 1
    assert len(read(task / "retries.jsonl")) == 4


def test_invalid_text(student: Student) -> None:
    """Reject reserved tokens, blank text and internal line breaks."""
    for text in ["  ", "x\nx", "<bad>", "x " * 11]:
        assert student.check(text).error


@pytest.mark.skipif(
    not os.environ.get("RTRA_REAL_TOKENIZER"), reason="explicit tokenizer integration"
)
def test_pinned_tokenizer() -> None:
    """Match the exact Student token IDs from the PRD."""
    student = load_student(home())
    check = student.check(" Hold lane and slow for the braking vehicle ahead. ")
    assert check.ids == [47427, 21272, 323, 6301, 369, 279, 72488, 7310, 8305, 13]
    assert not check.error
    assert student.check("<|im_start|>").error == "special token"
