"""Train the 003-A camera action adapter inside a dedicated rendered CARLA server."""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.distill.experiment import run


def main() -> None:
    """Parse explicit simulator and training inputs and start a single isolated run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/008-visual/train.toml")
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(home(), args.config, args.run_id, args.port, args.smoke)


if __name__ == "__main__":
    main()
