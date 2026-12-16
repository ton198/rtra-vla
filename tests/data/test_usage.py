"""Test sanitized cumulative Codex accounting with local synthetic event records."""

import json
from pathlib import Path

import pytest

from rtra_vla.data.storage import lines
from rtra_vla.data.usage import aggregate, record_usage


def test_teacher_usage(tmp_path: Path) -> None:
    """Use the final total exactly once, discard non-counters, require completion."""
    session = tmp_path / "events.jsonl"
    dest = tmp_path / "usage.json"
    rows = [{"type": "session_meta", "payload": {"agent_path": "/root/teacher"}}]
    for n in (1, 2):
        usage = {
            "input_tokens": n * 10,
            "cached_input_tokens": n,
            "output_tokens": n,
            "total_tokens": n * 11,
        }
        rows.append(
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {"total_token_usage": usage},
                },
            }
        )
    lines(session, rows)
    with pytest.raises(ValueError):
        record_usage(session, dest)
    rows.append(
        {
            "type": "event_msg",
            "payload": {"type": "task_complete", "last_agent_message": "excluded"},
        }
    )
    lines(session, rows)
    record_usage(session, dest)
    assert json.loads(dest.read_text()) == usage
    assert aggregate([{"codex_usage": usage}] * 2)["total_tokens"] == 44
    assert aggregate([{"codex_usage": usage}, {}]) is None
