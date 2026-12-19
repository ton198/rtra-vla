"""Compare two history interventions and optional RGB swaps on fixed CARLA recordings."""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.imitation.history import evaluate_history


def main() -> None:
    """Select the completed training run, matching configuration and a fresh output ID."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--views", nargs=2, metavar=("FAR_CASE", "NEAR_CASE"))
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    views = tuple(args.views) if args.views else None
    evaluate_history(home(), args.config, args.source, args.run_id, args.smoke, views)


if __name__ == "__main__":
    main()
