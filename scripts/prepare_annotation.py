"""Build per-clip tasks from an existing run and warm up the Student tokenizer."""

import argparse
import json

from rtra_vla.data.annotation import create_tasks
from rtra_vla.data.schema import Layout, Settings, home
from rtra_vla.data.tokenization import load_student


def main() -> None:
    """Respect the original run's frozen configuration on resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    layout = Layout(home(), parser.parse_args().run_id)
    config = Settings(**json.loads((layout.run / "summary/config.json").read_text()))
    load_student(layout.root)
    create_tasks(layout, config)
    print(layout.tasks)


if __name__ == "__main__":
    main()
