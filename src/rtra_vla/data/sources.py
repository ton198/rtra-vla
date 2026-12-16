"""Pinned Mini inventory and resumable downloads. Extraction belongs to bench2drive."""

import hashlib
import json
import subprocess
from pathlib import Path

REVISION = "ce56cfbc26edf7796586e26fd44644f0ac2f6bcc"
BASE = f"https://huggingface.co/datasets/rethinklab/Bench2Drive/resolve/{REVISION}"
FIRST = "HardBreakRoute_Town01_Route30_Weather3"
RAW = Path("raw/bench2drive/mini")


def sha256(path: Path) -> str:
    """Hash a file without loading the whole archive into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory() -> dict[str, dict]:
    """Read the original 0.0.4 docs/bench2drive_mini_10.json with pilot first."""
    path = Path("configs/mini.json")
    if (
        sha256(path)
        != "710cf3efa982172976e892ef702d33d550456039d5d4e82fdddbb56dc0fc2c6f"
    ):
        raise ValueError("Modified Mini inventory")
    entries = json.loads(path.read_text())
    return {
        name.removesuffix(".tar.gz"): entries[name]
        for name in sorted(entries, key=lambda name: not name.startswith(FIRST))
    }


def verify(path: Path, sha256_hex: str, size: int) -> None:
    """Reject corrupt or incomplete downloads before use."""
    if path.stat().st_size != size or sha256(path) != sha256_hex:
        raise ValueError(f"Size or SHA256 mismatch: {path}")


def fetch(url: str, path: Path, sha256_hex: str, size: int) -> None:
    """Resume partial transfers and only publish verified bytes. Never replace raw files."""
    if path.exists():
        verify(path, sha256_hex, size)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    if not partial.exists() or partial.stat().st_size < size:
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "-C", "-", "-o", str(partial), url],
            check=True,
        )
    verify(partial, sha256_hex, size)
    path.hardlink_to(partial)
    partial.unlink()
