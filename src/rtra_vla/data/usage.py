"""Read selected local Codex teacher counters without copying session content."""

import json
from pathlib import Path

from .storage import save

_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "total_tokens")


def record_usage(session: Path, destination: Path) -> None:
    """Save only the final cumulative counters of a completed, explicitly named subagent."""
    counters = None
    complete = False
    with session.open() as stream:
        meta = json.loads(next(stream))
        if meta["type"] != "session_meta" or not meta["payload"].get("agent_path"):
            raise ValueError("Expected a Codex subagent session")
        for line in stream:
            event = json.loads(line)
            if event["type"] != "event_msg":
                continue
            payload = event["payload"]
            if payload["type"] == "task_started":
                complete = False
            elif payload["type"] == "task_complete":
                complete = True
            elif payload["type"] == "token_count" and payload.get("info"):
                counters = payload["info"].get("total_token_usage")
    if not complete or not counters:
        raise ValueError("No completed teacher usage available")
    usage = {key: counters[key] for key in _FIELDS}
    if any(type(value) is not int or value < 0 for value in usage.values()):
        raise ValueError("Invalid Codex usage counters")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and json.loads(destination.read_text()) != usage:
        raise ValueError("Teacher usage already recorded with different values")
    save(destination, usage)


def aggregate(tasks: list[dict]) -> dict | None:
    """Report unknown totals if any included teacher lacks measured usage."""
    if not tasks or any(not task.get("codex_usage") for task in tasks):
        return None
    return {field: sum(t["codex_usage"][field] for t in tasks) for field in _FIELDS}
