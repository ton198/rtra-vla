"""Audit one completed task or publish the checked dataset for a terminal run."""

import argparse
import json

from rtra_vla.data.export import audit_task, export
from rtra_vla.data.schema import Layout, home
from rtra_vla.data.tokenization import load_student


def main() -> None:
    """Report a review sheet location or final pooled metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--audit", metavar="CLIP_ID")
    args = parser.parse_args()
    layout = Layout(home(), args.run_id)
    student = load_student(layout.root)
    if args.audit:
        print(audit_task(layout, args.audit, student))
    else:
        print(json.dumps(export(layout, student), indent=2))


if __name__ == "__main__":
    main()
