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
from rtra_vla.data.sources import REVISION, inventory, raw_dir
from rtra_vla.data.storage import save


def main() -> None:
    """Allocate a new version, record provenance and show each clip's disposition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument(
        "--base-batch", type=int, help="One-based Base batch. Omit for Mini."
    )
    args = parser.parse_args()
    layout = Layout(home(), args.run_id)
    batch = args.base_batch
    setup = "uv run scripts/download_mini.py"
    prepare_command = f"uv run scripts/prepare_data.py {layout.version}"
    if batch is not None:
        setup = f"uv run scripts/base_batches.py --download {batch}"
        prepare_command += f" --base-batch {batch}"
        try:
            entries = inventory(batch)
        except ValueError as error:
            parser.error(str(error))
        root = raw_dir(layout.root, batch)
        if any(not (root / f"{name}.tar.gz").is_file() for name in entries):
            parser.error(f"Missing Base archives. Run {setup}")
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
            "base_batch": batch,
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
                setup,
                prepare_command,
                f"uv run scripts/prepare_annotation.py {layout.version}",
                "Codex label-driving-clips per task",
                f"uv run scripts/export_dataset.py {layout.version}",
            ],
        },
    )
    results = prepare(layout, config, base_batch=batch)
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
