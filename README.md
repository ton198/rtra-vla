# RTRA-VLA

## 模型和实验

[Expert](src/rtra_vla/expert/) 读取 CARLA 特权状态生成示范。[RTRA-VLA](src/rtra_vla/vla/) 读取前视 RGB、车速和历史，用 Qwen3-VL 生成文字，并从最后一个决策 token 的隐藏状态预测转向、油门、制动、倒挡。动作编码器将实际执行的控制写回历史。[仿真接口和评分](src/rtra_vla/sim/)由两者共用。

| 任务 | 入口 | 配置与记录 |
| --- | --- | --- |
| 训练和校准专家 | [train_expert.py](scripts/train_expert.py) | [专家配置](configs/expert/) · [000 运行记录](experiments/000-planner/README.md) |
| 冻结 Qwen，训练动作接口 | [imitate.py](scripts/imitate.py) | [001 配置和结果](experiments/001-frozen-driving/README.md#h32-决策提示下的动作头联合适配) |
| 查看已录制的评测 | [模型架构与回放](https://ton198.github.io/rtra-vla-evaluation/#architecture) | [离线报告生成说明](experiments/001-frozen-driving/README.md#决策提示评测网页和视频) |

[001](experiments/001-frozen-driving/) 是一种训练方案。共享[模型定义](src/rtra_vla/vla/model.py)保留传入主干的梯度设置。[模仿学习入口](src/rtra_vla/imitation/experiment.py)冻结 Qwen，使用[训练模块](src/rtra_vla/imitation/training.py)更新动作解码器、回执编码器和动作类型向量。当前 h32 对照每步采样 32 个 token，使用最近 8 帧。复现时显式传入 `--variant focused --config experiments/001-frozen-driving/decision_training.toml`。命令行默认配置仍支持最初的 10 token 实验。

[模型尺寸](configs/vla.toml)和[道路课程](configs/course.toml)均可独立读取。训练仍需指定 Qwen 官方快照、专家权重和 CARLA。续训还需要对应的示范和起始检查点。

本地和清华服务器上的新旧运行统一存放在 `$RTRA_HOME/runs/000-planner/` 和 `$RTRA_HOME/runs/001-frozen-driving/`。迁移只更改实验目录名，运行 ID、权重和摘要校验值保持不变。历史命令与配置记录的是运行当时的路径。复现时用当前实验目录和原运行 ID 定位文件。需要复现重编号前已移除的实验时，使用 Git 提交 `aa27a1c` 及其锁文件。

在 Linux x86_64 上运行训练和仿真相关测试：

```bash
uv sync --locked --python 3.11 --group train --group sim
.venv/bin/python -m pytest -q
```

## 可选的 Bench2Drive 数据管线

001 的示范来自 CARLA，无需准备下面的离线标注。

从固定版本的 Bench2Drive Mini 和 Base 获取原始记录，配对专家动作，交由独立 Codex 子代理标注，再导出完整片段。数据模块只做离线生产和质量检查。训练模块负责动作归一化、历史窗口和离线验证。

**当前生产版本为强化意图版。** 统一使用 [label-driving-clips](.agents/skills/label-driving-clips/SKILL.md) 的英文提示词。Mini 选用运行 `20261217T022017Z-ac00f61` 的 10 段、2,285 帧。此前两版四维标注只用于对照，不能叠加计数。历史对照记录见提交 `aa27a1c`。

### 本地环境

使用 Linux、Git、curl、uv、sha256sum，在仓库根目录运行。默认持久化目录与仓库平级，路径为 `../rtra-vla-artifacts`，可用 `RTRA_HOME` 指向其他工作树外目录。只需 CPU。正式运行前确认使用已提交的代码。

```bash
export RTRA_HOME="${RTRA_HOME:-$(cd .. && pwd)/rtra-vla-artifacts}"
uv sync --locked
uv run --locked python -c 'import rtra_vla; print(rtra_vla.__file__)'
uv run --locked scripts/base_batches.py
```

### Base 标注交接

目标是覆盖 [官方 Base 清单](https://raw.githubusercontent.com/Thinklab-SJTU/Bench2Drive/0.0.4/docs/bench2drive_base_1000.json) 的 1,000 段。10 段已与 Mini 按名称、SHA256 和字节数核对，沿用上述强化意图版。其余 990 段按场景分散到 33 批，每批 30 段，批号从 1 开始。新增压缩包合计约 332 GB，按批下载并检查剩余磁盘。每批单独发布，最终清点时取选定 Mini 和每批一个有效版本，按 clip_id 去重，记录隔离段。不要将整个 datasets 目录直接拼接。

先看上面的批次列表。无记录时从第 1 批开始。已有 running 时先核对运行 ID、Git SHA、预处理是否完整和活动教师，再按下方恢复步骤继续。已有 success 的批次跳过，partial 或 failed 先查摘要及隔离原因。脚本展示所有历史运行，不会替用户覆盖或删除版本。第 1 批含 30 种场景，压缩包约 12.82 GB。

```bash
# 仅新批次执行，下载成功后再分配运行 ID
BATCH=1
uv run --locked scripts/base_batches.py --show "$BATCH"
uv run --locked scripts/base_batches.py --download "$BATCH" &&
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)-base-$BATCH" &&
RUN="$RTRA_HOME/runs/001-data-pipeline/$RUN_ID" &&
uv run --locked scripts/prepare_data.py "$RUN_ID" --base-batch "$BATCH" &&
uv run --locked scripts/prepare_annotation.py "$RUN_ID"
```

批号写入 `summary/run.json` 和逐段清单。预处理完成后检查 `prepared.jsonl` 与 `rejected.jsonl`。由主代理按下文分发、审查、导出和校验。Base 每批首个合格片段先独立验收，再继续剩余片段。中断时保留已标注内容，下一次会话可据批号和运行 ID 定位。只有预处理已完成的运行才能从标注阶段恢复。

### 单独复现 Mini

省略 `--base-batch` 保留 Mini 行为，首次需约 2.81 GB 的压缩包和 tokenizer。已完成 Mini 的 Base 生产无需重跑这一节。

```bash
uv run --locked scripts/download_mini.py
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
RUN="$RTRA_HOME/runs/001-data-pipeline/$RUN_ID"
uv run --locked scripts/prepare_data.py "$RUN_ID"
uv run --locked scripts/prepare_annotation.py "$RUN_ID"
```

下载会校验已有文件，对未完成的 `.part` 续传。遇到哈希错误时保留原件，先将损坏文件移出下载目录再重跑。准备阶段逐段独立验证，运行 ID 同时作为数据版本，禁止重用。检查 `$RTRA_HOME/processed/bench2drive/$RUN_ID/` 下的 `manifest.jsonl`、`prepared.jsonl` 和 `rejected.jsonl`。时长按配对帧数除以配置采样率估算。保留包括停车附近小负值在内的原始有限车速。

### 标注与恢复

在本地 Codex 会话中使用 [label-driving-clips](.agents/skills/label-driving-clips/SKILL.md)，给主代理上一步的运行 ID。每个合格片段由一个独立视觉子代理完成，先验收 prepared.jsonl 中的首段（Mini 为 HardBreakRoute），其余最多三段并行。Python 只管理任务和计数。每个子代理按顺序看完整联系表、控制表，再逐批复看和标注。需要时从 task.json 的 images 根目录加载原图。方案 A 允许教师看当前专家动作来选择关注的问题。强化意图的版本要求尽早明确有依据的驾驶意图，意图改变时在当帧更新，稳定时允许隐含延续。提交前连读相邻片段检查意图和语法。禁止复述当前控制指令或提前引用后续证据。

```bash
# 从当前运行读取首个合格片段，后续按同一文件依次分发其余片段
CLIP="$(uv run --locked python -c 'import json,sys; print(json.loads(next(open(sys.argv[1])))["clip_id"])' "$RTRA_HOME/processed/bench2drive/$RUN_ID/prepared.jsonl")"
TASK="$RUN/artifacts/annotation/$CLIP"
uv run scripts/validate_labels.py "$TASK"
# 教师在自己的任务目录准备本批 response.json
uv run scripts/validate_labels.py "$TASK" --preview < "$TASK/response.json"
uv run scripts/validate_labels.py "$TASK" --submit < "$TASK/response.json"
# 完整片段通过后由主代理独立验收
uv run scripts/export_dataset.py "$RUN_ID" --audit "$CLIP"
```

响应对象只有 `labels`，数组元素只有字符串字段 `frame_id`、`decision`。保留原始五位帧号。以校验器返回的 requested 为准，最多 16 帧。预检不消耗尝试次数。正式提交后，成功项锁定，失败项最多再写三次。损坏响应或重复、越界主键无法可靠配对，整批未锁定项记一次失败。禁止截断、补词或跳过未完成帧。尝试耗尽则隔离该段。

中断恢复沿用原 RUN_ID，重新运行 prepare_annotation 和不带选项的 validate_labels。后者按 attempts.jsonl 重建 labels.jsonl、retries.jsonl 和 progress.json。只继续 pending 段。对 complete 段检查 summary/samples 中的图像、原文、专家动作和时序，将抽查记录写入 summary/review.md 后导出。已归档运行使用新 ID 复现，不覆盖原件。

若本地有对应子代理的已结束会话日志，主代理在发布前按子代理和任务的实际对应关系运行 `uv run scripts/record_usage.py "$RUN_ID" "$CLIP" "$SESSION_JSONL"`。只保存最后一条累计输入、缓存命中、输出和总量，不复制会话内容。没有可用统计时省略此步。

### 发布与训练接口

```bash
uv run --locked scripts/export_dataset.py "$RUN_ID"
DATA="$RTRA_HOME/datasets/bench2drive/$RUN_ID"
(cd "$DATA" && sha256sum --quiet -c SHA256SUMS)
(cd "$RUN/summary" && sha256sum --quiet -c SHA256SUMS)
```

所有任务进入终态才可导出。只要有隔离段，运行状态就会标为 partial 或 failed。manifest.jsonl 列出本批各段的来源、排除、诊断和 tokenizer 信息。rejected.jsonl 记录隔离原因。accepted.jsonl 每行一个完整片段，rgb_front 相对于 DATA，发布目录含原始 JPEG。summary/report.md 包含图文抽查，metrics.json 保留分布与分母。Codex 用量不可得时为 null。

```python
from pathlib import Path
from rtra_vla.data.export import training_arrays
from rtra_vla.data.storage import read

dataset = Path("path/to/dataset")
for clip in read(dataset / "accepted.jsonl"):
    arrays = training_arrays(clip)
    first_image = dataset / arrays["rgb_front"][0]
```

CPU 数组按 T 帧排列。图像路径和车速分别为 [T] 字符串及 float32，专家索引为 [T] int64，决策 ID 为 [T, 10] int64，原始 [steer, throttle, brake, reverse] 为 [T, 4] float32。使用已保存的 ID。训练时每帧依次写入图像和速度、十个决策 token、一个专家动作嵌入。当前动作和索引都不能作为当前观测。以同帧 expert_assessment 的 arr_0[-1] 为准。固定 [TCP 表](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/8a08b07883f10b7d83f6bf5dd475bda91a91c50a/tools/gen_tcp_data.py#L67-L110) 中索引 30 至 38 的 reverse 为 1，其余为 0。该字段表示请求倒挡，不能从速度符号反推。前三维做连续监督，第四维做二分类监督。

离线标注使用固定的 10 token 预算。001 的生成长度由自身训练配置决定。

### 数据管线验证

```bash
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run pytest -q tests/data
RTRA_REAL_TOKENIZER=1 uv run pytest -q tests/data
```

默认测试使用内存词表和小型本地归档。最后一行还验证固定 Qwen3-VL-2B-Instruct tokenizer 与 PRD 示例的逐 ID 一致性。
