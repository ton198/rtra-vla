"""Check learning rates after a completed schedule and inside a resumed stage."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from rtra_vla.sft.config import Stage
from rtra_vla.sft.training import cosine_schedule


def test_extension_and_resume() -> None:
    """New peaks must update weights without clearing moments, including after interruption."""
    params = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
    opt = torch.optim.AdamW([{"params": [p]} for p in params])
    peaks = (1e-4, 5e-4)

    def step(schedule) -> None:
        """Apply a nonzero gradient to both parameters and advance the cosine."""
        for p in params:
            p.grad = torch.ones_like(p)
        opt.step()
        schedule.step()

    old = cosine_schedule(opt, 4, 0.25, Stage(1, 1), peaks, None)
    for _ in range(4):
        step(old)
    assert old.get_last_lr() == [0, 0]
    start = params[0].item()
    stage = Stage(2, 0.25)
    new = cosine_schedule(opt, 4, 0.25, stage, peaks, None)
    for _ in range(2):
        step(new)
    assert new.get_last_lr() == pytest.approx([2.5e-5, 1.25e-4])
    for _ in range(2):
        step(new)
    assert params[0].item() < start
    assert opt.state[params[0]]["step"].item() == 8
    saved = new.state_dict()
    resumed = cosine_schedule(opt, 4, 0.25, stage, peaks, saved)
    assert [g["lr"] for g in opt.param_groups] == new.get_last_lr()
    for _ in range(4):
        step(resumed)
    assert resumed.get_last_lr() == [0, 0]


@pytest.mark.parametrize("epochs,scale", [(0, 1), (3, 0), (2, float("nan"))])
def test_reject_invalid_stage(epochs: int, scale: float) -> None:
    """Invalid extension settings should fail before model allocation."""
    with pytest.raises(ValueError):
        Stage(epochs, scale)
