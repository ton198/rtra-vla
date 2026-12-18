"""Run a probe, a closed-loop pilot or a gated curriculum on a dedicated CARLA server."""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.rl.carla_experiment import Pilot, run_carla


def main() -> None:
    """Validate stage and supply the server port, run ID and optional recovery checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["probe", "smoke", "train"])
    parser.add_argument("run_id")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/004-closed-loop/train.toml")
    )
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65533 or (args.resume and args.mode != "train"):
        parser.error("Use a valid dedicated port and resume only in train mode")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run_carla(
        home(),
        args.run_id,
        Pilot.load(args.config),
        args.port,
        args.mode,
        args.resume,
        topic=args.config.resolve().parent.name,
    )


if __name__ == "__main__":
    main()
