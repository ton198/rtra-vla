"""Offline decision encoding with pinned Student vocabulary. No generation or padding."""

from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from .sources import fetch

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
SHA256 = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
BUDGET = 10


@dataclass(frozen=True)
class Check:
    """Keep measured length even for invalid decisions."""

    text: str
    ids: list[int]
    error: str | None


class Student:
    """Load the fast tokenizer and reject reserved tokens even inside plain text."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        """Remember the reserved vocabulary and disable automatic length changes."""
        self.tokenizer = tokenizer
        tokenizer.no_padding()
        tokenizer.no_truncation()
        self.reserved = set(tokenizer.get_added_tokens_decoder())

    def check(self, text: str) -> Check:
        """Measure one stripped fragment in isolation, without altering internal spaces."""
        text = text.strip()
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        error = None
        if not text:
            error = "empty"
        elif len(text.splitlines()) > 1:
            error = "newline"
        elif self.reserved.intersection(ids):
            error = "special token"
        elif len(ids) != BUDGET:
            error = "length"
        return Check(text, ids, error)


def load_student(root: Path) -> Student:
    """Fetch only tokenizer.json if absent and verify its SHA256 on each load."""
    path = root / "tokenizers" / REVISION / "tokenizer.json"
    fetch(
        f"https://huggingface.co/{MODEL}/resolve/{REVISION}/tokenizer.json",
        path,
        SHA256,
        7032403,
    )
    return Student(Tokenizer.from_file(str(path)))
