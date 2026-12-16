"""Atomic JSON snapshots and checksums. Label selection belongs to annotation."""

import json
import os
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile

from .sources import sha256


def write_text(path: Path, text: str) -> None:
    """Replace a derived file with a complete snapshot in its own directory."""
    with NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as stream:
        stream.write(text)
    os.replace(stream.name, path)


def save(path: Path, value: object) -> None:
    """Write strict, human-readable JSON."""
    write_text(
        path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def lines(path: Path, rows: Iterable[dict]) -> None:
    """Serialize one compact record per line in source order."""
    write_text(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
        ),
    )


def read(path: Path) -> list[dict]:
    """Read a JSONL snapshot, rejecting malformed records."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def checksums(folder: Path) -> None:
    """Generate sha256sum-compatible paths relative to a finished directory."""
    files = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    )
    write_text(
        folder / "SHA256SUMS",
        "".join(f"{sha256(path)}  {path.relative_to(folder)}\n" for path in files),
    )
