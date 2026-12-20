"""Validate the shared VLA dimensions without a model download or training dependency."""

from pathlib import Path

import pytest

from rtra_vla.vla.config import ModelConfig


def test_shared_architecture(tmp_path: Path) -> None:
    """Load the native window and reject invalid geometry and stale training fields."""
    source = Path("configs/vla.toml")
    cfg = ModelConfig.load(source)
    assert (cfg.frames, cfg.width, cfg.height) == (8, 512, 288)
    assert (cfg.head_width, cfg.embedding_width) == (1024, 256)
    invalid = tmp_path / "model.toml"
    for key, value in [("width", 513), ("head_width", 0), ("frames", 1)]:
        invalid.write_text(
            source.read_text().replace(
                f"{key} = {getattr(cfg, key)}", f"{key} = {value}"
            )
        )
        with pytest.raises(ValueError):
            ModelConfig.load(invalid)
    invalid.write_text(source.read_text() + "\nrank = 32\n")
    with pytest.raises(TypeError, match="rank"):
        ModelConfig.load(invalid)
