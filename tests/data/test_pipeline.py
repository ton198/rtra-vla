"""Small local archive and annotation tests. The pinned tokenizer test is opt-in."""

import gzip
import io
import json
import os
import subprocess
import sys
import tarfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers

from rtra_vla.data.actions import TCP_COMMIT, decode
from rtra_vla.data.annotation import create_tasks, process
from rtra_vla.data.bench2drive import prepare_clip
from rtra_vla.data.export import audit_task, export, training_arrays
from rtra_vla.data.quality import metrics
from rtra_vla.data.schema import ACTION_ORDER, Layout, Settings, home
from rtra_vla.data.sources import (
    FIRST,
    REVISION,
    base_batches,
    fetch,
    inventory,
    sha256,
)
from rtra_vla.data.storage import lines, read, save
from rtra_vla.data.tokenization import Student, load_student


@pytest.mark.parametrize("index", [-1, True, 6.3, 39, float("nan"), float("inf"), "1"])
def test_bad_action(index: object) -> None:
    """Invalid indices must never wrap, truncate or silently coerce."""
    with pytest.raises(ValueError):
        decode(index)


def test_actions() -> None:
    """Check steering order and boundaries of all forward groups and reverse."""
    assert decode(0) == (0, 0, 1, 0)
    assert decode(6.0) == (0.1, 0.7, 0, 0)
    assert decode(10) == (-0.7, 0.3, 0, 0)
    assert decode(20) == (0.7, 0.3, 0, 0)
    assert decode(21) == (-1, 0, 0, 0)
    assert decode(25) == (0, 1, 0, 0)
    assert decode(29) == (1, 0, 0, 0)
    for i, s in enumerate((-0.5, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.5), 30):
        assert decode(i) == (s, 0.5, 0.0, 1.0)
    assert len({decode(i) for i in range(39)}) == 39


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
                        {
                            "speed": speed,
                            "steer": 0,
                            "throttle": 0,
                            "brake": 1,
                            "reverse": False,
                        }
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


@pytest.mark.parametrize("fault", ["missing", "duplicate", "jpeg", "speed"])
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
                "action": [0, 0, 1, 0],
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


def test_reverse(tmp_path: Path) -> None:
    """Keep the expert reverse flag even when same-frame anno disagrees."""
    path = tmp_path / "archive.tar.gz"
    archive(path, "reverse")
    clip, details = prepare_clip(path, tmp_path / "images", "sample")
    assert [f.action for f in clip.frames] == [(-0.5, 0.5, 0.0, 1.0)] * 3
    assert details["control_differences"][0]["anno"][-1] is False
    assert training_arrays(
        {
            "clip_id": "sample",
            "frames": [asdict(f) | {"decision_ids": [0] * 10} for f in clip.frames],
        }
    )["action"][:, 3].tolist() == [1.0, 1.0, 1.0]


def _stage_release(tmp_path: Path, mode: str, base_batch: int | None = None) -> Layout:
    """Stage one complete tiny clip and explicitly reject the rest of its selection."""
    run = Layout(tmp_path, "test-run")
    summary = run.run / "summary"
    summary.mkdir(parents=True)
    entries = inventory(base_batch)
    first = next(iter(entries))
    selection = {} if base_batch is None else {"base_batch": base_batch}
    save(
        summary / "run.json", {"status": "running", "run_id": run.version, **selection}
    )
    archive_path = tmp_path / "sample.tar.gz"
    archive(archive_path, mode)
    clip, details = prepare_clip(archive_path, run.processed / "images", "sample")
    pilot = asdict(clip)
    pilot["clip_id"] = first
    (run.processed / "images/sample").rename(run.processed / "images" / first)
    for frame in pilot["frames"]:
        frame["rgb_front"] = frame["rgb_front"].replace("sample", first)
    lines(run.processed / "prepared.jsonl", [pilot])
    manifest = []
    for name, source in entries.items():
        row = {
            **source,
            **selection,
            "clip_id": name,
            "revision": REVISION,
            "tcp_commit": TCP_COMMIT,
            "action_order": list(ACTION_ORDER),
        }
        if name == first:
            row.update(**details, status="prepared", frames=3)
        else:
            row.update(status="rejected", reason="fixture")
        manifest.append(row)
    lines(run.processed / "manifest.jsonl", manifest)
    return run


@pytest.fixture
def publication(tmp_path: Path, student: Student) -> Layout:
    """Stage a tiny complete task and explicitly rejected remainder for offline export."""
    run = _stage_release(tmp_path, "")
    create_tasks(run, Settings(10, 2, 3))
    task = run.tasks / FIRST
    process(task, student, response((0, 10), (1, 9)))
    process(task, student, response((1, 10)))
    process(task, student, response((2, 10)))
    return run


def test_export(publication: Layout, student: Student) -> None:
    """Reload original images, training dtypes and metrics, then reject overwriting."""
    run = publication
    assert audit_task(run, FIRST, student).is_file()
    total = export(run, student)
    assert total["decision_tokens"] == 30
    assert total["rewrite_frames"] == 1
    assert total["adjacent_repeat_rate"] == 1
    assert len(read(run.dataset / "rejected.jsonl")) == 9
    for directory in (run.dataset, run.run / "summary"):
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=directory, check=True
        )
    (clip,) = read(run.dataset / "accepted.jsonl")
    arrays = training_arrays(clip)
    assert arrays["decision_ids"].shape == (3, 10)
    assert arrays["decision_ids"].dtype == np.int64
    assert arrays["action"].shape == (3, 4)
    assert arrays["action"].dtype == np.float32
    assert all((run.dataset / name).is_file() for name in arrays["rgb_front"])
    with pytest.raises(ValueError):
        export(run, student)


@pytest.mark.parametrize("filename", ["labels.jsonl", "frames.jsonl", "attempts.jsonl"])
def test_mutated_task(publication: Layout, student: Student, filename: str) -> None:
    """Reject independent changes to labels, input observations or successful attempts."""
    path = publication.tasks / FIRST / filename
    lines(path, read(path)[1:])
    with pytest.raises(ValueError):
        export(publication, student)
    assert not publication.dataset.exists()


def test_image_corruption(publication: Layout, student: Student) -> None:
    """A modified JPEG must prevent publication even if decisions are intact."""
    next((publication.processed / "images").rglob("*.jpg")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="image hash"):
        audit_task(publication, FIRST, student)


def test_metrics_boundaries() -> None:
    """Repetition across clip boundaries is excluded and concurrent times overlap."""
    frame = {
        "decision": "same",
        "action": [0, 0, 1, 0],
        "speed_mps": 0,
        "expert_action_index": 0,
    }
    task = {
        "rewritten_frames": 0,
        "started_utc": "2026-01-01T00:00:00Z",
        "ended_utc": "2026-01-01T00:00:02Z",
    }
    stats = metrics([{"frames": [frame]}] * 2, [task] * 2)
    assert stats["adjacent_pairs"] == 0 and stats["adjacent_repeat_rate"] is None
    assert stats["teacher_seconds"] == 4 and stats["annotation_wall_s"] == 2


def test_verified_cache(tmp_path: Path) -> None:
    """Promote complete partial bytes and avoid downloading or replacing verified raw files."""
    destination = tmp_path / "data"
    partial = tmp_path / "data.part"
    partial.write_bytes(b"archive")
    digest = sha256(partial)
    fetch("invalid://unused", destination, digest, 7)
    assert not partial.exists()
    fetch("invalid://unused", destination, digest, 7)
    with pytest.raises(ValueError, match="SHA256"):
        fetch("invalid://unused", destination, "bad", 7)
    assert destination.read_bytes() == b"archive"


def test_resume_transfer(tmp_path: Path) -> None:
    """Resume an incomplete local source with curl and require exact byte equality."""
    source = tmp_path / "source"
    source.write_bytes(b"123456789")
    destination = tmp_path / "download"
    (tmp_path / "download.part").write_bytes(b"123")
    fetch(source.as_uri(), destination, sha256(source), 9)
    assert destination.read_bytes() == source.read_bytes()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_hz": 0, "batch_size": 16, "max_rewrites": 3},
        {"sample_hz": 10, "batch_size": 17, "max_rewrites": 3},
        {"sample_hz": 10, "batch_size": 16, "max_rewrites": 4},
    ],
)
def test_reject_config(kwargs: dict) -> None:
    """Reject invalid sampling, contact sheet overflow and excessive retries."""
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_resume_from_journal(layout: Layout, student: Student) -> None:
    """Rebuild stale snapshots after a crash following durable journal publication."""
    task = layout.tasks / "sample"
    before = (task / "progress.json").read_bytes()
    process(task, student, response((0, 10), (1, 10)))
    (task / "progress.json").write_bytes(before)
    lines(task / "labels.jsonl", [])
    restored = process(task, student)
    assert restored["requested"] == ["00002"]
    assert len(read(task / "labels.jsonl")) == 2


@pytest.mark.parametrize("action", [[0, 0, 1], [0, 0, 1, 0.5], [0, 0, 1, 1]])
def test_training_action_contract(action: list[float]) -> None:
    """Reject legacy shapes, fractional gear flags and inconsistent expert commands."""
    frame = {
        "frame_id": "00000",
        "speed_mps": 1.0,
        "expert_action_index": 0,
        "rgb_front": "frame.jpg",
        "decision_ids": [0] * 10,
        "action": action,
    }
    with pytest.raises(ValueError):
        training_arrays({"clip_id": "sample", "frames": [frame]})


def test_reuse_accounting(publication: Layout, student: Student) -> None:
    """Retain original annotation lineage while excluding reused labels from new work."""
    save(publication.tasks / FIRST / "source.json", {"run_id": "old"})
    total = export(publication, student)
    assert total["reused_frames"] == 3
    stats = json.loads((publication.run / "summary/metrics.json").read_text())
    assert stats["current_run"]["frames"] == 0
    assert stats["clips"][FIRST]["reused"]
    assert (
        read(publication.dataset / "manifest.jsonl")[0]["annotation"][
            "label_source_run"
        ]
        == "old"
    )


def test_old_action_manifest(publication: Layout, student: Student) -> None:
    """Require re-preparation rather than silently mixing three- and four-channel data."""
    path = publication.processed / "manifest.jsonl"
    records = read(path)
    records[0]["action_order"].pop()
    lines(path, records)
    with pytest.raises(ValueError, match="provenance"):
        export(publication, student)


def test_reverse_terminal_clip(tmp_path: Path, student: Student) -> None:
    """Exercise reverse requests through contact sheet, task, export and reload."""
    run = _stage_release(tmp_path, "reverse")
    create_tasks(run, Settings(10, 16, 3))
    task = run.tasks / FIRST
    table = (task / "overview/000.txt").read_text().splitlines()
    assert table[0].endswith("steer throttle brake reverse")
    assert table[1].endswith("-0.5 0.5 0.0 1.0")
    process(task, student, response((0, 10), (1, 10), (2, 10)))
    total = export(run, student)
    assert total["reverse_indices"] == 3
    assert total["controls"]["reverse"] == {1.0: 3}
    arrays = training_arrays(read(run.dataset / "accepted.jsonl")[0])
    np.testing.assert_array_equal(
        arrays["action"], np.array([[-0.5, 0.5, 0, 1]] * 3, dtype=np.float32)
    )


def test_artifact_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Resolve the checkout sibling from other directories and honor explicit overrides."""
    checkout = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RTRA_HOME", raising=False)
    assert home() == checkout.parent / "rtra-vla-artifacts"
    monkeypatch.setenv("RTRA_HOME", str(tmp_path / "custom"))
    assert home() == tmp_path / "custom"
    monkeypatch.setenv("RTRA_HOME", str(checkout / "outputs"))
    with pytest.raises(ValueError, match="outside the repository"):
        home()


def test_base_coverage() -> None:
    """All 1,000 official archives are accounted for once, including unchanged Mini."""
    expected = json.loads(Path("configs/base.json").read_text())
    batches = base_batches()
    assert len(batches) == 33
    combined = inventory()
    assert len(combined) == 10
    for n, batch in enumerate(batches, 1):
        assert list(batch) == list(inventory(n))
        assert len(batch) == 30 and not combined.keys() & batch.keys()
        assert len({c.split("_")[0] for c in batch}) >= 25
        combined.update(batch)
    assert {name + ".tar.gz": meta for name, meta in combined.items()} == expected


@pytest.mark.parametrize("number", [0, -1, 34, True])
def test_invalid_base_number(number: int) -> None:
    """Do not allow out-of-range or boolean batch numbers to select another dataset."""
    with pytest.raises(ValueError, match="Base batch"):
        inventory(number)


def test_missing_base_files(tmp_path: Path) -> None:
    """A missed download must not allocate a run or quarantine a whole batch."""
    result = subprocess.run(
        [sys.executable, "scripts/prepare_data.py", "no-files", "--base-batch", "1"],
        env={**os.environ, "RTRA_HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0 and "Missing Base archives" in result.stderr
    assert not Layout(tmp_path, "no-files").run.exists()


def test_base_export(tmp_path: Path, student: Student) -> None:
    """Keep Base selection through review, publication and batch status."""
    run = _stage_release(tmp_path, "reverse", base_batch=1)
    name = next(iter(inventory(1)))
    create_tasks(run, Settings(10, 16, 3))
    process(run.tasks / name, student, response((0, 10), (1, 10), (2, 10)))
    assert audit_task(run, name, student).exists()
    stats = export(run, student)
    assert stats["quarantined_clips"] == 29 and stats["reverse_indices"] == 3
    assert "Base 第 1 批" in (run.run / "summary/report.md").read_text()
    assert {row["base_batch"] for row in read(run.dataset / "manifest.jsonl")} == {1}
    plan = subprocess.run(
        [sys.executable, "scripts/base_batches.py"],
        env={**os.environ, "RTRA_HOME": str(tmp_path)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert "test-run (partial)" in plan.stdout.splitlines()[1]


def test_base_batch_mismatch(tmp_path: Path, student: Student) -> None:
    """Fail the full inventory check if the recorded run changes to a different batch."""
    run = _stage_release(tmp_path, "", base_batch=1)
    save(
        run.run / "summary/run.json",
        {"run_id": run.version, "base_batch": 2, "status": "running"},
    )
    with pytest.raises(ValueError, match="inventory"):
        export(run, student)
    assert not run.dataset.exists()
