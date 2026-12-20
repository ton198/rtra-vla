"""Keep local simulator runs isolated and checksummed, even after an interrupted trial.

The caller supplies the effective configuration, metrics, checkpoint and report.
"""

import logging
import os
import platform
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from rtra_vla.data.schema import Layout
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import checksums, save, write_text

logger = logging.getLogger(__name__)


def _now() -> str:
    """Return an explicit timestamp for each lifecycle event."""
    return datetime.now(UTC).isoformat()


@contextmanager
def trial(
    root: Path, topic: str, run_id: str, config: dict, seed: int
) -> Iterator[Path]:
    """Claim a fresh run directory, log versions, and seal a complete or failed run."""
    path = root / "runs" / Layout(root, topic).version / Layout(root, run_id).version
    path.mkdir(parents=True, exist_ok=False)
    summary = path / "summary"
    for folder in (summary, path / "checkpoints", path / "logs", path / "artifacts"):
        folder.mkdir()
    handler = logging.FileHandler(path / "logs" / "events.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    package = logging.getLogger("rtra_vla")
    package.addHandler(handler)
    info = {
        "run_id": run_id,
        "seed": seed,
        "start": _now(),
        "status": "running",
        "command": sys.argv,
        "pid": os.getpid(),
        "output": str(path),
        "python": platform.python_version(),
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "lock_sha256": sha256(Path("uv.lock")),
        "packages": {name: version(name) for name in ("numpy", "carla", "torch")},
    }
    try:
        save(summary / "config.json", config)
        save(summary / "run.json", info)
        yield path
        for required in ("metrics.json", "report.md"):
            if not (summary / required).is_file():
                raise RuntimeError(f"Missing {required} in {summary}")
        info["status"] = "success"
    except BaseException as exc:
        info["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        )
        write_text(summary / "report.md", f"# {run_id}\n\n{type(exc).__name__} {exc}\n")
        logger.exception("Trial terminated")
        raise
    finally:
        info["end"] = _now()
        save(summary / "run.json", info)
        checksums(summary)
        package.removeHandler(handler)
        handler.close()
