"""Compare expert gear requests with current and next recorded gear flags.

Read the verified processed data only. The diagnostic never shifts supervision
or changes teacher inputs. Write a Markdown table to stdout for the run review.
"""

import argparse
from collections import Counter

from rtra_vla.data.schema import Layout, home
from rtra_vla.data.storage import read


def reverse_rows(clip: dict, meta: dict) -> list[dict]:
    """Recover the observed flag from differences, using exact agreement elsewhere."""
    differences = {d["frame_id"]: d for d in meta["control_differences"]}
    frames = clip["frames"]
    recorded = []
    for frame in frames:
        diff = differences.get(frame["frame_id"])
        value = diff["anno"][3] if diff else frame["action"][3]
        if value not in (0, 1):
            raise ValueError(
                f"Missing observed gear at {clip['clip_id']} {frame['frame_id']}"
            )
        recorded.append(int(value))
    result = []
    for i, frame in enumerate(frames):
        if not frame["action"][3]:
            continue
        result.append(
            {
                "clip": clip["clip_id"].split("_")[0],
                "frame": frame["frame_id"],
                "index": frame["expert_action_index"],
                "speed": frame["speed_mps"],
                "now": recorded[i],
                "next": recorded[i + 1] if i + 1 < len(frames) else None,
                "next_speed": frames[i + 1]["speed_mps"]
                if i + 1 < len(frames)
                else None,
            }
        )
    return result


def main() -> None:
    """Print every positive example with the observation available at the next step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    layout = Layout(home(), parser.parse_args().run_id)
    meta = {r["clip_id"]: r for r in read(layout.processed / "manifest.jsonl")}
    clips = read(layout.processed / "prepared.jsonl")
    rows = [row for clip in clips for row in reverse_rows(clip, meta[clip["clip_id"]])]
    n = sum(len(clip["frames"]) for clip in clips)
    count = Counter(row["index"] for row in rows)
    print("### 倒挡请求逐帧对照\n")
    print(
        f"配对 {n} 帧，专家倒挡请求 {len(rows)} 帧。阳性索引分布为 {dict(sorted(count.items()))}。"
    )
    print("表中 t+1 仅供诊断，训练标签取同帧专家指令。车速单位为 m/s。\n")
    print("|片段|帧 t|TCP 索引|anno.reverse t|anno.reverse t+1|车速 t|车速 t+1|")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        nxt = "缺失" if r["next"] is None else str(r["next"])
        speed = "缺失" if r["next_speed"] is None else f"{r['next_speed']:.3f}"
        print(
            f"|{r['clip']}|{r['frame']}|{r['index']}|{r['now']}|{nxt}|{r['speed']:.3f}|{speed}|"
        )


if __name__ == "__main__":
    main()
