"""Check that renumbering preserves run identity without moving archived outputs."""

from pathlib import Path

import pytest

from rtra_vla.sim.archives import checkpoint_source, run_source
from rtra_vla.sim.record import trial


def test_planner_checkpoint(tmp_path: Path) -> None:
    """Never combine a partial download with files from a different run directory."""
    reference = "runs/000-planner/example/checkpoints/policy.npz"
    archived = tmp_path / reference.replace("000-planner", "006-planner")
    archived.parent.mkdir(parents=True)
    archived.touch()
    assert checkpoint_source(tmp_path, reference) == archived
    current = tmp_path / reference
    current.parents[1].mkdir(parents=True)
    assert checkpoint_source(tmp_path, reference) == current


def test_archived_run_id(tmp_path: Path) -> None:
    """Read old driving runs and prevent new trials from shadowing them."""
    parent = tmp_path / "runs/001-frozen-driving"
    archived = parent.with_name("101-frozen-driving") / "fit"
    archived.mkdir(parents=True)
    assert run_source(parent, "fit") == archived
    assert run_source(parent, "eval") == parent / "eval"
    with pytest.raises(FileExistsError), trial(tmp_path, parent.name, "fit", {}, 42):
        pytest.fail("An archived ID cannot be reused")
    assert not parent.exists()
    with pytest.raises(ValueError):
        run_source(parent, "../fit")
