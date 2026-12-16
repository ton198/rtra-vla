"""Start a task, preview or submit a JSON batch. Text must come from its teacher."""

import argparse
import json
import sys
from pathlib import Path

from rtra_vla.data.annotation import process
from rtra_vla.data.schema import home
from rtra_vla.data.tokenization import load_student


def main() -> None:
    """Report next requested IDs or per-frame measurements to the assigned agent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preview", action="store_true")
    group.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    raw = sys.stdin.read() if args.preview or args.submit else None
    result = process(args.task, load_student(home()), raw, preview=args.preview)
    print(json.dumps(result, ensure_ascii=False))
    if result.get("status") == "rejected":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
