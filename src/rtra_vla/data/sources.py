"""Pinned Mini and Base inventories and resumable downloads. Extraction belongs to bench2drive."""

import hashlib
import json
import logging
import subprocess
from pathlib import Path

REVISION = "ce56cfbc26edf7796586e26fd44644f0ac2f6bcc"
DOWNLOAD_ROOT = (
    f"https://huggingface.co/datasets/rethinklab/Bench2Drive/resolve/{REVISION}"
)
FIRST = "HardBreakRoute_Town01_Route30_Weather3"
BASE_BATCH_SIZE = 30
_MINI_SHA = "710cf3efa982172976e892ef702d33d550456039d5d4e82fdddbb56dc0fc2c6f"
_BASE_SHA = "548c4d7f580ea74b10f3703f48a6a7e7781b706b425813997521c82cef461b08"
logger = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    """Hash a file without loading the whole archive into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _entries(name: str, expected: str) -> dict[str, dict]:
    """Read an exact copy of the named Bench2Drive 0.0.4 JSON inventory."""
    path = Path("configs") / f"{name}.json"
    if sha256(path) != expected:
        raise ValueError(f"Modified {name} inventory")
    return {
        key.removesuffix(".tar.gz"): value
        for key, value in json.loads(path.read_text()).items()
    }


def base_batches() -> list[dict[str, dict]]:
    """Distribute each scenario across batches, excluding verified Mini overlaps."""
    base = _entries("base", _BASE_SHA)
    for clip, meta in _entries("mini", _MINI_SHA).items():
        if base.pop(clip, None) != meta:
            raise ValueError(f"Mini and Base disagree on {clip}")
    # Group by scenario, mix towns/routes by archive digest and deal round-robin.
    ordered = sorted(base, key=lambda c: (c.split("_")[0], base[c]["sha256"]))
    count = (len(ordered) + BASE_BATCH_SIZE - 1) // BASE_BATCH_SIZE
    batches = []
    for i in range(count):
        names = sorted(ordered[i::count], key=lambda c: base[c]["size"])
        batches.append({name: base[name] for name in names})
    return batches


def inventory(base_batch: int | None = None) -> dict[str, dict]:
    """Select a one-based Base batch or the complete legacy Mini pilot."""
    if base_batch is None:
        mini = _entries("mini", _MINI_SHA)
        return {name: mini[name] for name in sorted(mini, key=lambda c: c != FIRST)}
    batches = base_batches()
    if type(base_batch) is not int or not 1 <= base_batch <= len(batches):
        raise ValueError(f"Base batch must be in 1..{len(batches)}")
    return batches[base_batch - 1]


def raw_dir(root: Path, base_batch: int | None) -> Path:
    """Keep archives for non-Mini clips separate from existing Mini files."""
    return root / "raw/bench2drive" / ("mini" if base_batch is None else "base")


def download(root: Path, base_batch: int | None = None) -> list[str]:
    """Fetch a single selection, logging failures and returning their clip IDs."""
    failed = []
    for clip, meta in inventory(base_batch).items():
        path = raw_dir(root, base_batch) / f"{clip}.tar.gz"
        try:
            fetch(f"{DOWNLOAD_ROOT}/{path.name}", path, meta["sha256"], meta["size"])
            logger.info("verified %s", clip)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            logger.error("%s: %s", clip, error)
            failed.append(clip)
    return failed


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
