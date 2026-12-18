"""Start a CPU model-based planning trial against a dedicated local CARLA process."""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.planner.experiment import run


def main() -> None:
    """Resolve experiment inputs and hand off to the isolated trial runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/006-planner/train.toml")
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(home(), args.config, args.run_id, args.port, args.smoke)


if __name__ == "__main__":
    main()
