"""Resolve input runs while pre-renumbering archives remain in use.

Keep each run intact, including its signed-off manifests. Only trial allocates output.
"""

from pathlib import Path

from rtra_vla.data.schema import Layout

_PREVIOUS_NAMES = {
    "000-planner": "006-planner",
    "001-frozen-driving": "101-frozen-driving",
}


def run_source(parent: Path, run_id: str) -> Path:
    """Prefer an entire current run, even if only some files have been downloaded."""
    current = parent / Layout(parent, run_id).version
    previous = _PREVIOUS_NAMES.get(parent.name)
    if previous and not current.exists():
        archived = parent.with_name(previous) / run_id
        if archived.exists():
            return archived
    return current


def checkpoint_source(root: Path, reference: str) -> Path:
    """Look up a configured run checkpoint, leaving unrelated paths unchanged."""
    parts = Path(reference).parts
    if len(parts) >= 4 and parts[0] == "runs" and parts[1] in _PREVIOUS_NAMES:
        return run_source(root / "runs" / parts[1], parts[2]).joinpath(*parts[3:])
    return root / reference


def previous_reference(reference: str) -> str:
    """Translate only the topic prefix when checking a historical manifest."""
    for current, previous in _PREVIOUS_NAMES.items():
        prefix = f"runs/{current}/"
        if reference.startswith(prefix):
            return f"runs/{previous}/" + reference.removeprefix(prefix)
    return reference
