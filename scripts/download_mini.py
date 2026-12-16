"""Verify or fetch all Mini archives. Preparation runs separately."""

import logging
import subprocess

from rtra_vla.data.schema import home
from rtra_vla.data.sources import BASE, RAW, fetch, inventory

logger = logging.getLogger(__name__)


def main() -> None:
    """Try each archive independently and report failed downloads."""
    logging.basicConfig(level=logging.INFO)
    failures = []
    for clip, meta in inventory().items():
        path = home() / RAW / f"{clip}.tar.gz"
        try:
            fetch(f"{BASE}/{path.name}", path, meta["sha256"], meta["size"])
            logger.info("verified %s", clip)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            logger.error("%s", error)
            failures.append(clip)
    if failures:
        raise SystemExit(f"Failed: {failures}")


if __name__ == "__main__":
    main()
