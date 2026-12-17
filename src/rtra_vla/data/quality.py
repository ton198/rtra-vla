"""Compute quality statistics and assemble an evidence report for delivered clips."""

from collections import Counter
from datetime import datetime
from itertools import pairwise
from pathlib import Path

from .schema import ACTION_ORDER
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
        "reverse_indices": sum(int(f["action"][3]) for f in frames),
        "indices": Counter(f["expert_action_index"] for f in frames),
        "controls": {
            name: Counter(f["action"][i] for f in frames)
            for i, name in enumerate(ACTION_ORDER)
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


def report(summary: Path, stats: dict, *, base_batch: int | None = None) -> str:
    """Include relative links to checked image samples and optional coordinator observations."""
    total = stats["total"]
    current = stats["current_run"]
    current_wall = (
        f"{current['annotation_wall_s']:.1f} 秒" if current["clips"] else "无新增任务"
    )
    selection = "Mini" if base_batch is None else f"Base 第 {base_batch} 批"
    rows = [
        f"# Bench2Drive {selection} 数据质量报告",
        "",
        f"本轮新标注 {current['frames']} 帧，复用 {total['reused_frames']} 帧。表中 ＊ 号标识原样复用的片段，其耗时和用量来自原运行。",
        "",
        f"交付 {total['clips']} 段，共 {total['frames']} 帧、{total['decision_tokens']} 个 Student token。隔离 {len(stats['rejected'])} 段。",
        "",
        f"共排除 {total['excluded_boundary_records']} 条无配对边界记录。隔离段中已确认配对 {total['quarantined_paired_frames']} 帧。交付的动作中有 {total['reverse_indices']} 帧带 TCP 倒挡索引。倒挡标志来自指定动作表，不足以证明车辆实际倒车。",
        "",
        "|片段|帧|token|首轮通过|返工|相邻重复|标注秒数|anno 差异帧|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in [*stats["clips"].items(), ("合计", total)]:
        if not m["frames"]:
            continue
        if m.get("reused"):
            name += " ＊"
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
            f"各段标注累计 {total['teacher_seconds']:.1f} 秒。合计墙钟时间跨越所有来源运行，包含运行间隔。本轮新增标注累计 {current['teacher_seconds']:.1f} 秒，墙钟时间 {current_wall}。",
            "",
            "首轮指首次正式提交，预检不计入。返工率按至少重写一次的帧计算。重复率按段内相邻文本完全相同的对数除以段内相邻对总数计算。动作索引、四个控制维度的计数及逐段统计见 [metrics.json](metrics.json)。",
            "",
            "保留原始有符号车速。时长按有效帧数除以采样率估算。同帧 anno 控制量仅用于诊断，专家指令取同帧 TCP 索引。逐帧差异和边界排除项见 manifest.jsonl。",
            "",
            "## 异常与排除",
            "",
        ]
    )
    if not stats["rejected"]:
        rows.append("全部片段通过，无隔离。")
    rows.extend(f"- {r['clip_id']} {r['reason']}" for r in stats["rejected"])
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
        if m.get("reused"):
            name += " ＊"
        usage = m["codex_usage"]
        if usage:
            rows.append(
                f"|{name}|{usage['input_tokens']:,}|{usage['cached_input_tokens']:,}|{usage['output_tokens']:,}|{usage['total_tokens']:,}|"
            )
        else:
            rows.append(f"|{name}|未知|未知|未知|未知|")
    if current["codex_usage"]:
        usage = current["codex_usage"]
        rows.append(
            f"|本轮新增|{usage['input_tokens']:,}|{usage['cached_input_tokens']:,}|{usage['output_tokens']:,}|{usage['total_tokens']:,}|"
        )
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
            "每行从左至右按时间排列，车速单位为 m/s，动作依次为转向、油门、制动和倒挡标志。有正式返工时附首次返工附近帧。Teacher 可预览完整片段，标签属于事后解释。抽查无法证明每帧均无未来信息泄漏。",
            "",
        ]
    )
    notes = summary / "review.md"
    if notes.exists():
        rows.append(notes.read_text())
    for name in stats["clips"]:
        rows.extend([f"### {name}", "", f"![{name}](samples/{name}.jpg)", ""])
    return "\n".join(rows) + "\n"
