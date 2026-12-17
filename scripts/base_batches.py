"""Inspect Base coverage or fetch one numbered batch. No runs or labels are created."""

import argparse
import json
import logging
from collections import defaultdict

from rtra_vla.data.schema import RUNS, home
from rtra_vla.data.sources import base_batches, download, inventory


def show_batches() -> None:
    """List all matching run IDs, including interrupted or repeated batches."""
    runs = defaultdict(list)
    for path in sorted((home() / RUNS).glob("*/summary/run.json")):
        run = json.loads(path.read_text())
        if run.get("base_batch") is not None:
            runs[run["base_batch"]].append(f"{run['run_id']} ({run['status']})")
    print("batch  clips  scenarios  archive_GB  runs")
    for batch, items in enumerate(base_batches(), 1):
        size = sum(meta["size"] for meta in items.values())
        scenarios = len({clip.split("_")[0] for clip in items})
        history = ", ".join(runs[batch]) or "-"
        print(
            f"{batch:5}  {len(items):5}  {scenarios:9}  {size / 1e9:10.2f}  {history}"
        )


def main() -> None:
    """Show the plan by default. Download only on an explicit batch number."""
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--show", type=int, metavar="N", help="Print ordered clip metadata"
    )
    options.add_argument(
        "--download", type=int, metavar="N", help="Fetch and verify this batch"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        if args.show is not None:
            print(json.dumps(inventory(args.show), indent=2))
        elif args.download is not None:
            failed = download(home(), args.download)
            if failed:
                raise SystemExit(f"Failed: {failed}")
        else:
            show_batches()
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
