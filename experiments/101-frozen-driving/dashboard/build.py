"""Build a self-contained CARLA viewer from an archived h32 course and its frame pack.

The archive contains the 48 student runs and 12 expert observations. Only actual
measurements and validated student responses are joined to the observation frames.
"""

import argparse
import base64
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
STAGES = ("initial", "joint", "online-1", "online-2")
HISTORY = {
    "原提示": "20261220T054003Z-2915032-s42-sample32",
    "预测优先": "20261220T071938Z-a6af516-s42-predict32",
    "直接预测 · 前导零": "20261220T074700Z-56e1634-s42-direct-padded",
    "直接预测 · 无前导零": "20261220T074702Z-56e1634-s42-direct-plain",
    "决策 · 保留历史": "20261220T080120Z-2fdca01-s42-decision-with",
    "决策 · 移除历史": "20261220T080122Z-2fdca01-s42-decision-without",
}


def read(path: Path) -> dict:
    """Read a single archived record."""
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path) -> list[dict]:
    """Read a simulator trace in its original order."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def history(runs: Path, digest: str) -> list[dict]:
    """Compare only completed sampled evaluations initialized with the same weights."""
    out = []
    for label, name in HISTORY.items():
        d = runs / name / "summary"
        if (
            read(d / "run.json")["status"] != "success"
            or read(d / "config.json")["stage_sha256"] != digest
        ):
            raise ValueError(f"Invalid historical comparison {name}")
        m = read(d / "metrics.json")["qwen"]
        out.append(
            {
                "label": label,
                "run": name,
                "mae": m["matched"]["normalized_mae"],
                "repeated": m["matched"]["repeated"],
                "pairs": m["matched"]["with_history"],
                "passes": sum(
                    r["successes"] for r in m["evaluation"]["results"].values()
                ),
                "collisions": sum(
                    r["collisions"] for r in m["evaluation"]["results"].values()
                ),
            }
        )
    return out


def response(t: dict, s: dict) -> dict:
    """Require the same observation ID and exactly 32 generated token IDs."""
    if t["frame"] != s["frame"] or len(s["tokens"]) != 32:
        raise ValueError(f"Wrong frame or token count at {t['frame']}")
    return {"text": s["text"], "action": s["student"]}


def clip_data(ticks: list[dict], responses: dict, record: dict | None) -> list[dict]:
    """Keep pre-action observations separate from the outcome of executing each command."""
    if not ticks or any(len(v) != len(ticks) for v in responses.values()):
        raise ValueError("Inconsistent response counts")
    if record and (
        record["steps"] != len(ticks) or record["collision"] != ticks[-1]["collision"]
    ):
        raise ValueError("Course record differs from trajectory")
    result = []
    for i, t in enumerate(ticks):
        if (
            t["teacher_controlled"] != (record is None)
            or t["frame"] != ticks[0]["frame"] + i
        ):
            raise ValueError("Unexpected intervention or missing observation")
        item = {
            "frame": t["frame"],
            "speed": t["speed_mps"],
            "gap": t["target"]["gap"],
            "expert": t["teacher"],
            "executed": t["executed"],
            "after": t["next_speed_mps"],
            "clearance": t["clearance_m"],
            "collision": t["collision"],
            "offset": t["offset_m"],
            "progress": t["progress_m"],
        }
        if record:
            s = responses["student"][i]
            if (
                s["request"] != t["command"]
                or max(
                    abs(a - b) for a, b in zip(t["command"], t["executed"], strict=True)
                )
                > 0.002
            ):
                raise ValueError("Mismatched command receipt")
            item.update(response(t, s))
        else:
            item["models"] = {k: response(t, v[i]) for k, v in responses.items()}
        result.append(item)
    return result


def collect(run: Path) -> dict:
    """Assemble all stages and verify teacher labels against their source manifest."""
    folder = run / "summary"
    metrics = read(folder / "metrics.json")
    config = read(folder / "config.json")
    info = read(folder / "run.json")
    env = read(folder / "environment.json")
    if (
        run.name != "20261220T081911Z-f110773-s42-decisionFit"
        or info["status"] != "success"
        or info["run_id"] != run.name
        or config["camera"]["budget"] != 32
    ):
        raise ValueError("Expected the decisionFit archive matching this report")
    demo = run.parent / config["demonstrations"]["id"]
    manifest = read(demo / "summary/metrics.json")["held_out"]["files"]
    d = run / "artifacts"
    routes = list(config["simulation"]["held_out"])
    names = [
        f"{r}-{case}" for r in routes for case in ("straight", "stop-16", "stop-13")
    ]
    if len(names) != 12 or set(names) != set(manifest):
        raise ValueError("Unexpected held-out split")
    episodes = {}
    for k in STAGES:
        stage = metrics["stages"][k]
        records = {
            f"{r['scene']}-{r['case']}": r
            for group in stage["evaluation"]["results"].values()
            for r in group["records"]
        }
        episodes[k] = {}
        for name in names:
            source = d / f"test-{k}"
            ticks = lines(source / f"{name}.jsonl")
            answers = lines(source / f"{name}-student.jsonl")
            episodes[k][name] = {
                "record": records[name],
                "ticks": clip_data(ticks, {"student": answers}, records[name]),
            }
    episodes["expert"] = {}
    for name in names:
        src = demo / "artifacts/held_out" / f"{name}.jsonl"
        if hashlib.sha256(src.read_bytes()).hexdigest() != manifest[name]["labels"]:
            raise ValueError(f"Expert label checksum mismatch {name}")
        answers = {k: lines(d / f"teacher-test-{k}" / f"{name}.jsonl") for k in STAGES}
        episodes["expert"][name] = {"ticks": clip_data(lines(src), answers, None)}
    return {
        "id": run.name,
        "sha": info["git_sha"],
        "seed": info["seed"],
        "start": info["start"],
        "end": info["end"],
        "routes": routes,
        "episodes": episodes,
        "metrics": metrics,
        "config": {
            "simulation": {k: config["simulation"][k] for k in ("course", "dt")},
            "camera": {"prompt": config["camera"]["prompt"]},
        },
        "env": {"carla": env["carla"]},
        "history": history(run.parent, metrics["initialization"]["sha256"]),
    }


def frame_data(data: dict, archive: Path) -> dict:
    """Index WebP bytes by original episode and simulation frame without interpolation."""
    frames = {}
    with zipfile.ZipFile(archive) as z:
        for stage, episodes in data["episodes"].items():
            folder = "held_out" if stage == "expert" else "test-" + stage
            for name, episode in episodes.items():
                key = stage + "/" + name
                frames[key] = []
                for t in episode["ticks"]:
                    raw = z.read(f"{folder}/{name}/{t['frame']}.webp")
                    if raw[8:12] != b"WEBP":
                        raise ValueError(f"Invalid frame at {key}")
                    frames[key].append(base64.b64encode(raw).decode("ascii"))
        if sum(map(len, frames.values())) != len(z.namelist()):
            raise ValueError("Unexpected or missing video frames")
    return frames


def build(run: Path, archive: Path, output: Path) -> None:
    """Embed the verified evaluation, playback code and frames in one offline file."""
    data = collect(run)
    frames = frame_data(data, archive)
    page = (ROOT / "index.html").read_text()
    page = page.replace("/*STYLES*/", (ROOT / "style.css").read_text()).replace(
        "/*APP*/", (ROOT / "app.js").read_text()
    )
    payload = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    page = page.replace("/*DATA*/", payload).replace(
        "/*FRAMES*/", json.dumps(frames, separators=(",", ":"))
    )
    output.write_text(page, encoding="utf-8")
    print(
        len(frames),
        "clips",
        sum(map(len, frames.values())),
        "frames",
        output.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "archive", "output"):
        parser.add_argument(arg, type=Path)
    options = parser.parse_args()
    build(options.run, options.archive, options.output)
