"""Compare unchanged and mutually exclusive CARLA controls on a frozen student."""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.imitation.evaluation import evaluate_actuation


def main() -> None:
    """Select a verified student run, output ID and dedicated rendered CARLA instance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--source", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/101-frozen-driving/train.toml")
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    evaluate_actuation(
        home(), args.config, args.source, args.run_id, args.port, args.smoke
    )


if __name__ == "__main__":
    main()
