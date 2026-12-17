"""Verify or fetch all Mini archives. Preparation runs separately."""

import logging

from rtra_vla.data.schema import home
from rtra_vla.data.sources import download


def main() -> None:
    """Try each archive independently and report failed downloads."""
    logging.basicConfig(level=logging.INFO)
    failures = download(home())
    if failures:
        raise SystemExit(f"Failed: {failures}")


if __name__ == "__main__":
    main()
