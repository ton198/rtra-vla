"""Associate one completed teacher's local token counters with an unarchived run."""

import argparse
import json
from pathlib import Path

from rtra_vla.data.schema import Layout, home
from rtra_vla.data.sources import inventory
from rtra_vla.data.usage import record_usage


def main() -> None:
    """Read only the session explicitly identified by the coordinator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("clip_id", choices=inventory())
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    layout = Layout(home(), args.run_id)
    progress = json.loads((layout.tasks / args.clip_id / "progress.json").read_text())
    run = json.loads((layout.run / "summary/run.json").read_text())
    if progress["status"] == "pending" or run["status"] != "running":
        parser.error("Record usage after the teacher finishes and before export")
    record_usage(args.session, layout.run / "artifacts/usage" / f"{args.clip_id}.json")


if __name__ == "__main__":
    main()
