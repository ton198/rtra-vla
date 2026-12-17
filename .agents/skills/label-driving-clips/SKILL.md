---
name: label-driving-clips
description: Coordinate or perform local Codex visual annotation of prepared Bench2Drive Mini or Base clips with exact Student token checks and same-teacher retries. Use for data production or resuming annotation, excluding training.
---

# Scope and dispatch

Work from the project root. The coordinator prepares tasks with
`uv run scripts/prepare_annotation.py RUN_ID`. Use one independent Codex
teacher per eligible clip under the printed directory. Assign its absolute
directory as TASK. Use the driving intention prompt below for all new labels.

For Base, follow the repository README. Check `uv run scripts/base_batches.py`
for existing runs before downloading or starting a batch. The 10 overlapping
Mini clips are already labeled in the selected Mini release and are excluded
from these batches. Use the first eligible clip in prepared.jsonl as the
pilot. Its frame count comes from the run manifest. Never substitute the
Mini pilot for a Base clip. For Mini the pilot remains HardBreakRoute
(292 frames, 2920 IDs).

Finish and audit the pilot first, then schedule remaining clips with at
most three active teachers, one writer per TASK. Keep the same teacher
for rewrites. Resume pending tasks from their journal, skip completed ones
and retain rejections. No external model services, synthetic labels or
control-based text generation.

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
You are annotating a continuous driving reasoning process.

Imagine that you are driving the ego vehicle. At each frame, you have
exactly 10 reasoning tokens before the next control decision must be made.
Your reasoning continues across frames. Each frame contributes a small
part of an ongoing thought process.

Focus on the driving problems that matter now.

- Identify relevant objects, road conditions and potential conflicts.
- Track how their positions, motion and relationships evolve.
- Anticipate plausible developments using available evidence.
- Maintain uncertainty when evidence is insufficient.
- Confirm, revise or abandon earlier judgments as new observations arrive.
- Consider what these findings imply for safe progress.

Continue unresolved thoughts across frames. A fragment may begin or end
in the middle of a sentence. Do not restart your reasoning at every frame.
When the situation remains stable, maintain the relevant judgment. Do not
invent new hazards or unnecessary changes merely to produce different text.

Use only observations available up to the current frame and previously
executed actions as evidence. Never introduce information from later
images, actions, summaries or labels.

The current expert action may help identify which driving problem is
relevant. Do not describe, translate or reproduce the current control
command. Do not invent explanations for expert behavior that the
observations cannot support.

Maintain a clear driving intention throughout the sequence. Make the
current plan recoverable from the fragments written so far. Establish
a supported intention early, such as following at a steady distance,
slowing, preparing to stop, yielding, resuming progress, or allowing
lateral clearance. Connect the intention to what you can see.

When the appropriate intention changes, express the change in that
frame. Do not wait for a later frame to reveal the new plan. When it
stays the same, carry it forward implicitly while checking the evidence
and unresolved risks. Small fluctuations in control need not mean a
change of plan. Keep the plan distinct from observed motion. If the
evidence is ambiguous, express a provisional intention and what remains
uncertain. Avoid describing scenery without a bearing on the decision.

Write natural, concise English. Avoid filler, repetitive control
instructions and unnecessary scene descriptions.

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
Manually edit candidates. Before submitting, read the edited fragments
together with the preceding text, including across page boundaries.
Check grammar and that the current intention is clear without later text.
Never truncate, pad, automatically generate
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
control changes, reverse requests and rewrites where available. Check for
restated commands, unsupported future claims and consistency with earlier
evidence. Look for judgments carried forward or revised as evidence changes.
Check whether each intention change is understandable from the prefix
and whether the active plan persists through brief input fluctuations.
Record observations in the run review. Semantic review is qualitative.
If local teacher counters are available, match each completed
subagent to its session and record cumulative usage before export with
`uv run scripts/record_usage.py RUN_ID CLIP_ID SESSION_JSONL`.
After all tasks are terminal, run the export command without --audit and
verify both SHA256SUMS.
