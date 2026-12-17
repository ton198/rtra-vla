"""Launch a fresh offline SFT run, smoke test or standalone checkpoint evaluation."""

import argparse
import logging
from pathlib import Path

from rtra_vla.data.schema import home
from rtra_vla.data.tokenization import REVISION
from rtra_vla.sft.config import Config, Stage
from rtra_vla.sft.experiment import run_experiment


def main() -> None:
    """Resolve paths and mode before allocating the run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "smoke", "evaluate"])
    parser.add_argument("run_id")
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/002-sft/train.toml")
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, help="Resume an epoch or evaluate its weights"
    )
    parser.add_argument(
        "--extend-epochs",
        type=int,
        help="Start another cosine schedule at a completed checkpoint",
    )
    parser.add_argument(
        "--lr-scale", type=float, help="Multiplier on both original peak learning rates"
    )
    args = parser.parse_args()
    extension = None
    if args.extend_epochs is not None or args.lr_scale is not None:
        if (
            args.mode == "evaluate"
            or not args.checkpoint
            or args.extend_epochs is None
            or args.lr_scale is None
        ):
            parser.error(
                "Extension requires train or smoke, --checkpoint, --extend-epochs and --lr-scale"
            )
        extension = Stage(args.extend_epochs, args.lr_scale)
    if (
        args.mode == "evaluate"
        and not args.checkpoint
        or args.mode == "smoke"
        and args.checkpoint
        and not extension
    ):
        parser.error(
            "Evaluation requires a checkpoint and smoke checkpoints require an extension"
        )
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    root = home()
    run_experiment(
        root,
        args.run_id,
        Config.load(args.config),
        args.model or root / "models" / REVISION,
        args.mode,
        args.checkpoint,
        extension,
    )


if __name__ == "__main__":
    main()
