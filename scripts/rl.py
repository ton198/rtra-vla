"""Select one discount arm and launch offline training or a short checkpoint smoke test."""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.rl.config import Settings
from rtra_vla.rl.experiment import run_experiment
from rtra_vla.sft.config import Config


def main() -> None:
    """Validate CLI choices before creating an exclusive run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "train"])
    parser.add_argument("run_id")
    parser.add_argument("--gamma", type=float, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/003-continuous-rl/train.toml")
    )
    parser.add_argument(
        "--sft-config", type=Path, default=Path("experiments/002-sft/train.toml")
    )
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume and args.mode == "smoke":
        parser.error("Smoke exercises resume internally")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run_experiment(
        home(),
        args.run_id,
        Config.load(args.sft_config),
        Settings.load(args.config, args.gamma),
        args.mode == "smoke",
        args.resume,
    )


if __name__ == "__main__":
    main()
