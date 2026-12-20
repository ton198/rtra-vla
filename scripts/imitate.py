"""Record a shared CARLA course or fit the frozen Qwen camera on that course."""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.imitation.config import VARIANTS
from rtra_vla.imitation.experiment import run


def main() -> None:
    """Resolve one isolated demonstration or student run and its dedicated simulator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/001-frozen-driving/train.toml")
    )
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument(
        "--demos", help="completed CARLA demonstration run ID for a student"
    )
    parser.add_argument(
        "--approaches",
        help="paired CARLA ID for diagnostics, also used in training when pair_weight is set",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run(
        home(),
        args.config,
        args.run_id,
        args.port,
        args.variant,
        args.demos,
        args.smoke,
        args.approaches,
    )


if __name__ == "__main__":
    main()
