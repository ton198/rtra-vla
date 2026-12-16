"""Initialize one run and prepare all verified archives. No task or dataset export."""

import argparse
import json
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version

from rtra_vla.data.annotation import now
from rtra_vla.data.bench2drive import prepare
from rtra_vla.data.schema import Layout, home, settings
from rtra_vla.data.sources import REVISION
from rtra_vla.data.storage import save


def main() -> None:
    """Allocate a new version, record provenance and show each clip's disposition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    layout = Layout(home(), parser.parse_args().run_id)
    config = settings()
    layout.run.mkdir(parents=True)
    (layout.run / "logs").mkdir()
    summary = layout.run / "summary"
    summary.mkdir()
    save(summary / "config.json", asdict(config))
    save(
        summary / "run.json",
        {
            "run_id": layout.version,
            "status": "running",
            "started_utc": now(),
            "seed": None,
            "git_sha": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "environment": {
                "python": platform.python_version(),
                **{name: version(name) for name in ("numpy", "pillow", "tokenizers")},
            },
            "data_revision": REVISION,
            "processed": str(layout.processed),
            "dataset": str(layout.dataset),
            "tasks": str(layout.tasks),
            "commands": [
                "uv run scripts/download_mini.py",
                f"uv run scripts/prepare_data.py {layout.version}",
                f"uv run scripts/prepare_annotation.py {layout.version}",
                "Codex label-driving-clips per task",
                f"uv run scripts/export_dataset.py {layout.version}",
            ],
        },
    )
    results = prepare(layout, config)
    for row in results:
        print(
            json.dumps(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("image_sha256", "control_differences")
                }
                | {"differences": len(row.get("control_differences", []))}
            )
        )


if __name__ == "__main__":
    main()
