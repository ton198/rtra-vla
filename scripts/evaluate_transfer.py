"""Run a locked student's zero-intervention transfer test on a dedicated new map."""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.imitation.transfer import evaluate_transfer


def main() -> None:
    """Resolve the source configuration and independent test roads for a new run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--roads", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    evaluate_transfer(
        home(), args.config, args.roads, args.source, args.run_id, args.port, args.smoke
    )


if __name__ == "__main__":
    main()
