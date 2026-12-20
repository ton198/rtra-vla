"""对相同的 CARLA 专家录像比较生成长度和历史文字。

仅在推理时改变相机输入。记录固定长度输出、原动作头在 h10 和 hK 的提议，
以及屏蔽特殊 token 前模型首次首选 EOS 的位置。不执行车辆控制。
"""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor, nn

from rtra_vla.data.schema import Layout, home
from rtra_vla.data.sources import sha256
from rtra_vla.data.storage import read, save, write_text
from rtra_vla.data.tokenization import BUDGET
from rtra_vla.imitation.config import Plan
from rtra_vla.imitation.episodes import (
    Recording,
    compare,
    read_recording,
    replay_recordings,
)
from rtra_vla.imitation.evaluation import evaluation_plan
from rtra_vla.imitation.experiment import load_camera
from rtra_vla.imitation.history import history_delta
from rtra_vla.imitation.policy import Camera
from rtra_vla.imitation.training import Sample, fingerprint, restore
from rtra_vla.planner.record import trial
from rtra_vla.sft.model import controls
from rtra_vla.sft.windows import Collator

EXPERIMENT = Path(__file__).resolve().parent
WIDTHS = (BUDGET, 32, 64)
CLIPS = tuple(
    f"{scene}-{lesson}"
    for lesson in ("straight", "stop-13", "stop-16")
    for scene in (0, 6)
)


def _prompt(text: str, width: int) -> str:
    """Change only the exact length in the example-free instruction."""
    rule = f"Use exactly {BUDGET} English tokens."
    if text.count(rule) != 1:
        raise ValueError("Expected a unique length instruction")
    return text.replace(rule, f"Use exactly {width} English tokens.")


class Readouts:
    """Observe each batch of LM logits without changing the greedy selection or cache."""

    def __init__(self, camera: Camera) -> None:
        """Keep only the highest scoring ID and one intermediate action per row."""
        self.camera = camera
        self.top: list[Tensor] = []
        self.early: list[Tensor] = []

    def observe(
        self, module: nn.Module, args: tuple[Tensor, ...], logits: Tensor
    ) -> None:
        """The input predicting token eleven is h10. Capture it before any special-ID mask."""
        if len(self.top) % self.camera.decision_tokens == BUDGET:
            self.early.append(controls(self.camera.model.head(args[0].float())))
        self.top.append(logits.argmax(-1))

    def align(self, clips: list[Recording], samples: list[Sample]) -> list[dict]:
        """Map time-major active rows back to the clip-major replay order."""
        width = self.camera.decision_tokens
        eos = self.camera.model.base.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos)
        if not eos_ids.issubset(self.camera.model.forbidden.tolist()):
            raise ValueError("Fixed-length decoding requires masked end tokens")
        lengths = [len(c.ticks) for c in clips]
        if len(self.top) != max(lengths) * width:
            raise ValueError("Unexpected number of LM projections")
        diagnostics = {}
        for t in range(max(lengths)):
            active = [(c.name, c.ticks[t]["frame"]) for c in clips if t < len(c.ticks)]
            ids = torch.stack(self.top[t * width : (t + 1) * width], 1).tolist()
            early = self.early[t].tolist() if width > BUDGET else [None] * len(active)
            for key, tokens, action in zip(active, ids, early, strict=True):
                stop = next((i for i, x in enumerate(tokens) if x in eos_ids), None)
                diagnostics[key] = (stop, action)
        result = []
        for sample in samples:
            d = sample.decision
            stop, action = diagnostics.pop((sample.clip, d.frame))
            early = action if action is not None else list(d.proposal)
            result.append({"before_eos": stop, "h10": early})
        if diagnostics:
            raise ValueError("Unmatched replay rows")
        return result


def _replay(
    camera: Camera, clips: list[Recording], folder: Path
) -> tuple[dict, list[dict]]:
    """Replay one arm and align student proposals with reference labels after inference."""
    folder.mkdir()
    samples = []
    extra = []
    for i in range(0, len(clips), 2):
        pair = clips[i : i + 2]
        probe = Readouts(camera)
        with camera.model.base.lm_head.register_forward_hook(probe.observe):
            batch = replay_recordings(camera, pair, folder)
        extra.extend(probe.align(pair, batch))
        # Release cached image features before starting the next pair.
        samples.extend(
            replace(s, decision=replace(s.decision, images=[])) for s in batch
        )
        del batch
        print(folder.name, pair[0].name, len(samples), flush=True)
    recorded = [r for c in clips for r in read(folder / f"{c.name}.jsonl")]
    if any(len(r["tokens"]) != camera.decision_tokens for r in recorded):
        raise ValueError("Unexpected number of generated tokens")
    rows = [r | e for r, e in zip(recorded, extra, strict=True)]
    early = [
        replace(
            s,
            decision=replace(
                s.decision, proposal=tuple(e["h10"]), request=tuple(e["h10"])
            ),
        )
        for s, e in zip(samples, extra, strict=True)
    ]
    metrics = compare(samples)
    metrics["h10_normalized_mae"] = compare(early)["normalized_mae"]
    metrics["preferred_eos"] = sum(r["before_eos"] is not None for r in rows)
    metrics["unique_text"] = len({r["text"] for r in rows})
    return metrics, rows


def _write_rows(
    path: Path, clips: list[Recording], results: dict[str, list[dict]]
) -> None:
    """Write aligned texts, h10 and hK pedals, and preferred end positions in one table."""
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        columns = ["片段", "步", "帧号", "车速 m/s", "净距 m", "专家油门", "专家制动"]
        for key in results:
            columns.extend(
                f"{key} {name}"
                for name in (
                    "原文",
                    "首次首选EOS前长度",
                    "h10油门",
                    "h10制动",
                    "末位油门",
                    "末位制动",
                )
            )
        writer.writerow(columns)
        ticks = [(c.name, i, t) for c in clips for i, t in enumerate(c.ticks, 1)]
        for (name, i, t), *rows in zip(ticks, *results.values(), strict=True):
            gap = t["target"]["gap"] if "stop" in name else ""
            line = [name, i, t["frame"], t["speed_mps"], gap, *t["teacher"][1:3]]
            for row in rows:
                if row["frame"] != t["frame"]:
                    raise ValueError(f"Different frame in {name} step {i}")
                line.extend(
                    [
                        row["text"],
                        row["before_eos"],
                        *row["h10"][1:3],
                        *row["student"][1:3],
                    ]
                )
            writer.writerow(line)


def _sweep(camera: Camera, plan: Plan, clips: list[Recording], path: Path) -> dict:
    """Keep the same clip pairing for every width, checking first frames across text modes."""
    arms = {}
    outputs = {}
    for width in WIDTHS:
        collate = Collator(
            camera.collate.processor,
            _prompt(plan.sft.prompt, width),
            plan.sft.width,
            plan.sft.height,
            frame_question=plan.frame_question,
        )
        for mode in ("with", "without"):
            key = f"{width}_{mode}"
            current = replace(
                camera,
                collate=collate,
                decision_tokens=width,
                history_text=mode == "with",
            )
            folder = path / "artifacts" / key
            arms[key], outputs[key] = _replay(current, clips, folder)
            if mode == "without":
                arms[key]["history_delta"] = history_delta(
                    path / "artifacts" / f"{width}_with", folder
                )
            save(path / "logs" / f"{key}.json", arms[key])
            _write_rows(path / "logs" / f"{key}.csv", clips, {key: outputs[key]})
    _write_rows(path / "summary/steps.csv", clips, outputs)
    return arms


def _report(arms: dict) -> str:
    """Summarize paired training-road replays, with no closed-loop claims."""
    lines = [
        "# Fixed expert replay",
        "",
        "Town03 scenes 0 and 6. Each arm uses the same expert receipts. Only previous text is omitted in the without arms.",
        "The head was trained at h10. hK probes a different readout for longer generations. No controls were executed.",
        "",
        "| Arm | Frames | h10 MAE | hK MAE | Repeated | Preferred EOS before limit |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, m in arms.items():
        lines.append(
            f"| {key} | {m['frames']} | {m['h10_normalized_mae']:.5f} | {m['normalized_mae']:.5f} | {m['repeated']}/{m['with_history']} | {m['preferred_eos']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Restore a locked checkpoint with its own configuration before changing prompts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=EXPERIMENT / "observations.toml",
        help="Focused camera configuration for the replay, defaulting to RGB and speed only",
    )
    args = parser.parse_args()
    root = home()
    runs = root / "runs" / EXPERIMENT.name
    source = runs / Layout(root, args.source).version
    plan, origin = evaluation_plan(EXPERIMENT / "steady.toml", source, False)
    candidate = Plan.load(args.config, "focused", False)
    if (
        replace(candidate.schedule, focus=plan.schedule.focus) != plan.schedule
        or candidate.simulation() != plan.simulation()
    ):
        raise ValueError("Expected only instruction changes")
    reference = origin["demonstrations"]
    demo = runs / Layout(root, reference["id"]).version
    manifest = demo / "summary/metrics.json"
    if sha256(manifest) != reference["manifest_sha256"]:
        raise ValueError("Demonstration manifest changed")
    files = json.loads(manifest.read_text())["train"]["files"]
    clips = [
        read_recording(
            demo / "artifacts/train", name, files, (plan.sft.width, plan.sft.height)
        )
        for name in CLIPS
    ]
    if any(
        not t["teacher_controlled"] or t["command"] != t["teacher"]
        for c in clips
        for t in c.ticks
    ):
        raise ValueError("Require teacher-controlled histories")
    camera = load_camera(root, plan)
    restore(
        source / "checkpoints/student.pt", origin["sha256"], camera, plan.sft.prompt
    )
    camera.model.requires_grad_(False)
    cfg = {
        "source": origin,
        "parameters": fingerprint(camera.model),
        "device": torch.cuda.get_device_name(),
        "clips": CLIPS,
        "batch_size": 2,
        "history_text": [True, False],
        "cameras": [
            candidate.camera()
            | {"budget": k, "prompt": _prompt(candidate.sft.prompt, k)}
            for k in WIDTHS
        ],
    }
    with trial(root, EXPERIMENT.name, args.run_id, cfg, plan.schedule.seed) as path:
        arms = _sweep(camera, candidate, clips, path)
        if fingerprint(camera.model) != cfg["parameters"]:
            raise RuntimeError("Action parameters changed")
        save(
            path / "summary/metrics.json",
            {
                "arms": arms,
                "excluded": 0,
                "peak_bytes": torch.cuda.max_memory_allocated(),
            },
        )
        write_text(path / "summary/report.md", _report(arms))


if __name__ == "__main__":
    main()
