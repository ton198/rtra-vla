---
name: label-driving-clips
description: Coordinate or perform local Codex visual annotation of prepared Bench2Drive Mini clips with exact Student token checks and same-teacher retries. Use for data production or resuming annotation, excluding training.
---

# Scope and dispatch

Work from the project root. The coordinator prepares tasks with
`uv run scripts/prepare_annotation.py RUN_ID`. Use one independent Codex
teacher per eligible clip under the printed directory. Assign its absolute
directory as TASK. Finish and audit HardBreakRoute (292 frames, 2920 IDs)
first. Then schedule remaining clips with at most three active teachers,
one writer per TASK. Keep the same teacher for rewrites. Resume pending
tasks from their journal, skip completed ones and retain rejections. No
external model services, synthetic labels or control-based text generation.

# Assigned teacher

Work only on the assigned clip. Start or resume with
`uv run scripts/validate_labels.py "$TASK"`. First view **all** ordered
`overview/NNN.jpg` sheets and read each matching .txt speed and expert
control table. Use image viewing tools. Then revisit each requested
page and table in sequence, consulting originals under the task.json
images root plus frames.jsonl rgb_front when details matter. Maintain
continuity across pages. On resume read earlier locked decisions.

Use the following shared instruction for initial and replacement labels.

~~~text
Write one continuous sequence of English driving judgments across frames.
Each decision is a short fragment relevant to the current action. Continue
an earlier thought when useful. Track unresolved questions and revise or
discard earlier judgments when new evidence warrants it. A fragment may
end mid-thought. If nothing changes, the same judgment may stand.

For each frame, use only observations up to that frame and earlier actions
as evidence. Use the current expert action to identify the decision to
explain. Do not infer an unseen cause from that action. Later images,
actions, summaries of future events, and later labels cannot justify an
earlier claim. Express uncertainty when the evidence is inconclusive.
Do not copy numeric controls, invent intent, or add filler.

Each decision must contain EXACTLY 10 tokens under the specified Student
tokenizer. This applies only to the decision string, including punctuation.
Keep each frame_id unchanged. Return one JSON object with a labels array.
Each item must contain only frame_id and decision. No extra commentary.
~~~

## Initial request

~~~text
Review the entire driving clip before labeling. Each frame contains a
frame_id, front image, ego state, and the expert action associated with it.
The action order is [steer, throttle, brake, reverse]. The last value is
a binary reverse gear request. A request does not establish backward motion
or a pedal brake application. Use speed and visible evidence. Do not give
real-world instructions to shift into reverse while moving.

Follow the driving situation in chronological order. Return one fragment
for every requested frame_id.
~~~

## Replacement request

~~~text
Return replacements only for the listed frame_ids. Use the previous
fragments and measured token counts where available. Preserve supported
judgments and their degree of uncertainty. Keep the reasoning coherent
with neighboring fragments without moving later evidence into earlier
frames. Leave all locked fragments unchanged and omit them from the reply.
~~~


## Local protocol

For exactly the requested IDs on this page supply JSON on stdin, shaped
`{"labels":[{"frame_id":"00000","decision":"..."}]}`. You can pair
individually authored lines with requested IDs in code. Use
`uv run scripts/validate_labels.py "$TASK" --preview` for optional counting.
Manually edit candidates. Never truncate, pad, automatically generate
phrases or skip frames. Use `--submit` instead of `--preview` to commit
one batch. The response identifies locked count, next requested IDs, page,
failed texts, lengths and accepted neighbors. Rewrite only failed IDs,
at most three rewrites per frame. Never edit snapshots directly.
Stop at complete or rejected. Report coverage, notable evidence and
uncertainties to the coordinator, including any available usage statistics.

# Coordinator review

Independently recheck saved IDs, actions and images via
`uv run scripts/export_dataset.py RUN_ID --audit CLIP_ID`. Inspect the
generated sample images and text in chronological order for ordinary motion,
control changes, reverse requests and rewrites where available. Check for unsupported future
claims and consistency with earlier evidence and controls. Record observations
in the run's review. Semantic review is qualitative. If local teacher counters are available, match each completed
subagent to its session and record cumulative usage before export with
`uv run scripts/record_usage.py RUN_ID CLIP_ID SESSION_JSONL`.
After all tasks are
terminal, run the export command without --audit and verify both SHA256SUMS.
