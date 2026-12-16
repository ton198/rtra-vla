"""Compute quality statistics and assemble an evidence report for delivered clips."""

from collections import Counter
from datetime import datetime
from itertools import pairwise
from pathlib import Path

from .tokenization import BUDGET
from .usage import aggregate


def metrics(clips: list[dict], tasks: list[dict]) -> dict:
    """Pool frame counts and adjacent pairs within clips, retaining parallel wall time."""
    frames = [f for clip in clips for f in clip["frames"]]
    n = len(frames)
    pairs = n - len(clips)
    identical = sum(
        a["decision"] == b["decision"]
        for clip in clips
        for a, b in pairwise(clip["frames"])
    )
    rewritten = sum(t["rewritten_frames"] for t in tasks)
    starts = [datetime.fromisoformat(t["started_utc"]) for t in tasks]
    ends = [datetime.fromisoformat(t["ended_utc"]) for t in tasks]
    return {
        "frames": n,
        "clips": len(clips),
        "decision_tokens": n * BUDGET,
        "first_pass_frames": n - rewritten,
        "first_pass_rate": (n - rewritten) / n if n else None,
        "rewrite_frames": rewritten,
        "rewrite_rate": rewritten / n if n else None,
        "equal_adjacent_pairs": identical,
        "adjacent_pairs": pairs,
        "adjacent_repeat_rate": identical / pairs if pairs else None,
        "annotation_wall_s": (max(ends) - min(starts)).total_seconds()
        if starts
        else None,
        "teacher_seconds": sum(
            (b - a).total_seconds() for a, b in zip(starts, ends, strict=True)
        ),
        "codex_usage": aggregate(tasks),
        "indices": Counter(f["expert_action_index"] for f in frames),
        "controls": {
            name: Counter(f["action"][i] for f in frames)
            for i, name in enumerate(("steer", "throttle", "brake"))
        },
        "speed_range_mps": [
            min(f["speed_mps"] for f in frames),
            max(f["speed_mps"] for f in frames),
        ]
        if frames
        else None,
    }


def _distribution(counts: dict) -> str:
    """Format numeric values alongside their raw frame counts."""
    return "，".join(f"{value} × {count}" for value, count in sorted(counts.items()))


def _rejection_rows(rejected: list[dict]) -> list[str]:
    """Distinguish unrepresentable action indices from observed vehicle motion."""
    rows = []
    for row in rejected:
        name = row["clip_id"]
        if "paired_frames" not in row:
            rows.append(f"- {name} {row['reason']}")
            continue
        rows.append(
            f"- {name} 共配对 {row['paired_frames']} 帧，{row['paired_duration_s']:.1f} 秒。整段隔离，未交付任何帧。"
        )
        for item in row["invalid_frames"]:
            message = f"  - 帧 {item['frame_id']}，{item['reason']}"
            if "anno_reverse" in item:
                message += f"，车速 {item['speed_mps']:.3f} m/s，anno.reverse={item['anno_reverse']}"
            rows.append(message)
    return rows


def report(summary: Path, stats: dict) -> str:
    """Include relative links to checked image samples and optional coordinator observations."""
    total = stats["total"]
    rows = [
        "# Bench2Drive Mini 数据质量报告",
        "",
        f"交付 {total['clips']} 段，共 {total['frames']} 帧、{total['decision_tokens']} 个 Student token。隔离 {len(stats['rejected'])} 段。",
        "",
        f"共排除 {total['excluded_boundary_records']} 条无配对边界记录。隔离段中已确认配对 {total['quarantined_paired_frames']} 帧，其中 {total['reverse_indices']} 帧带 TCP 倒挡索引。倒挡标志来自指定动作表，不足以证明车辆实际倒车。",
        "",
        "|片段|帧|token|首轮通过|返工|相邻重复|标注秒数|anno 差异帧|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in [*stats["clips"].items(), ("合计", total)]:
        if not m["frames"]:
            continue
        rate = (
            "无相邻帧"
            if m["adjacent_repeat_rate"] is None
            else f"{m['adjacent_repeat_rate']:.2%}"
        )
        rows.append(
            f"|{name}|{m['frames']}|{m['decision_tokens']}|{m['first_pass_rate']:.2%}|{m['rewrite_rate']:.2%}|{rate}|{m['annotation_wall_s']:.1f}|{m['control_differences']}|"
        )
    rows.extend(
        [
            "",
            f"各段标注累计 {total['teacher_seconds']:.1f} 秒。合计墙钟时间从首段开始到末段结束，包含检查和调度间隔。",
            "",
            "首轮指首次正式提交，预检不计入。返工率按至少重写一次的帧计算。重复率按段内相邻文本完全相同的对数除以段内相邻对总数计算。动作索引、三个控制维度的计数及逐段统计见 [metrics.json](metrics.json)。",
            "",
            "保留原始有符号车速。时长按有效帧数除以采样率估算。同帧 anno 控制量仅用于诊断，专家指令取同帧 TCP 索引。逐帧差异和边界排除项见 manifest.jsonl。",
            "",
            "## 异常与排除",
            "",
        ]
    )
    rows.extend(_rejection_rows(stats["rejected"]))
    rows.extend(
        [
            "",
            "## Codex Teacher 用量",
            "",
            "只计已交付片段的独立标注子代理，取各会话最终累计计数。输入包含缓存命中和重复上下文。不含主代理开发与审阅，不能用总 token 数直接推算费用。",
            "",
            "|片段|输入|其中缓存命中|输出|总 token|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, m in [*stats["clips"].items(), ("合计", total)]:
        usage = m["codex_usage"]
        if usage:
            rows.append(
                f"|{name}|{usage['input_tokens']:,}|{usage['cached_input_tokens']:,}|{usage['output_tokens']:,}|{usage['total_tokens']:,}|"
            )
        else:
            rows.append(f"|{name}|未知|未知|未知|未知|")
    rows.extend(["", "## 已交付片段的边界排除", ""])
    for name, m in stats["clips"].items():
        rows.append(
            f"- {name} 排除 "
            + "，".join(f"{x['frame_id']} {x['reason']}" for x in m["excluded"])
        )
    rows.extend(["", "## 动作分布", "", "各项按原始值 × 出现帧数列出。"])
    for name, m in [("合计", total), *stats["clips"].items()]:
        rows.extend(
            ["", f"### {name}", "", f"- TCP 索引 {_distribution(m['indices'])}"]
        )
        rows.extend(
            f"- {key} {_distribution(counts)}" for key, counts in m["controls"].items()
        )
    rows.extend(
        [
            "",
            "## 视觉抽查",
            "",
            "每行从左至右按时间排列，车速单位为 m/s，动作依次为转向、油门和制动。有正式返工时附首次返工附近帧。Teacher 可预览完整片段，标签属于事后解释。抽查无法证明每帧均无未来信息泄漏。",
            "",
        ]
    )
    notes = summary / "review.md"
    if notes.exists():
        rows.append(notes.read_text())
    for name in stats["clips"]:
        rows.extend([f"### {name}", "", f"![{name}](samples/{name}.jpg)", ""])
    return "\n".join(rows) + "\n"
