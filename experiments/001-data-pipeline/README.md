# 001 · Bench2Drive Mini 同帧动作与真实标注

记录首轮数据生产的来源、操作和验收。通用操作见[仓库使用说明](../../README.md)，标注规则见[共享 skill](../../.agents/skills/label-driving-clips/SKILL.md)。本轮只做离线数据生产。

## 运行记录

- 运行 ID 为 `20261216T225818Z-aea3f7d`，本地 CPU 运行，无训练种子。工作区外的运行目录为 `$RTRA_HOME/runs/001-data-pipeline/20261216T225818Z-aea3f7d/`。
- `aea3f7d` 负责原始文件校验、预处理、联系表与标注协议。导出与隔离段复查由 `74942fa` 加入，`1fc251a` 增加本地用量核算。三者沿用同一动作表、数据源和 tokenizer。复现整条链路可使用 `1fc251a`。
- 固定数据 revision 为 `ce56cfbc26edf7796586e26fd44644f0ac2f6bcc`，十个压缩包共 2,812,733,742 字节。每包均核对官方大小和 SHA256。动作表提交为 `8a08b07883f10b7d83f6bf5dd475bda91a91c50a`。Qwen3-VL-2B-Instruct tokenizer revision 为 `89644892e4d85e24eaac8bacfd4f463576704203`。
- 配对按原帧号，动作来自同帧专家索引。对照为同帧 anno 三维控制量，每维绝对误差容限为 1e-6。首段车速、索引及动作与独立探针 `20261216T221543Z-86dd28c` 的 292 条记录全部一致。

## 复现

在新运行目录执行以下命令。指定独立子代理执行每段真实视觉标注，每段先通读所有联系表和动作，再逐批复看、预检并提交。先验收 HardBreakRoute，再并行标注其余可表示片段。检查报告在新运行中的样例并独立填写 review.md。重新标注可能得到不同的英文表述。验证既有发布版本使用下方校验命令即可。

```bash
export RTRA_HOME="${RTRA_HOME:-$(cd .. && pwd)/rtra-vla-artifacts}"
uv sync --locked
uv run scripts/download_mini.py
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
uv run scripts/prepare_data.py "$RUN_ID"
uv run scripts/prepare_annotation.py "$RUN_ID"
# 按 label-driving-clips 分发任务，每段标注结束后执行以下两步
uv run scripts/export_dataset.py "$RUN_ID" --audit "$CLIP"
# 如能获取该教师的会话日志
uv run scripts/record_usage.py "$RUN_ID" "$CLIP" "$SESSION_JSONL"
# 所有任务终止并完成抽查后发布
uv run scripts/export_dataset.py "$RUN_ID"
```

```bash
ID=20261216T225818Z-aea3f7d
(cd "$RTRA_HOME/datasets/bench2drive/$ID" && sha256sum --quiet -c SHA256SUMS)
(cd "$RTRA_HOME/runs/001-data-pipeline/$ID/summary" && sha256sum --quiet -c SHA256SUMS)
```

## 覆盖缺口

每段排除首个无观测专家记录和末个无专家观测，得到 2,285 个同帧配对。下列七段的 23 帧在指定 TCP 表中带倒挡标志，三维动作无法表达，按约定整段隔离。所有 23 帧的 anno.reverse 均为 false，尚不能确定实际车辆倒挡状态。完整索引、速度及诊断见发布目录的 rejected.jsonl。

|隔离片段|配对帧|原始帧号|
|---|---:|---|
|ConstructionObstacle|206|00048、00170|
|ControlLoss|349|00090、00093、00141、00147、00175|
|DynamicObjectCrossing|213|00087、00091|
|OppositeVehicleTakingPriority|133|00037、00039、00050|
|ParkedObstacle|163|00063、00081|
|VehicleTurningRoute|227|00083、00098、00111、00137、00163、00173|
|YieldToEmergencyVehicle|148|00022、00042、00099|

## 交付结果

归档状态为 `partial`。十段均有结果，三段进入训练集，七段在标注前整段隔离。覆盖 846 / 2,285 个配对帧，约 37.0%。保留同帧专家指令，未用 anno 替代，未拼接隔离段的局部轨迹。

|片段|帧|决策 token|批次|anno 差异帧|标注秒数|
|---|---:|---:|---:|---:|---:|
|HardBreakRoute|292|2,920|19|89|304.4|
|AccidentTwoWays|348|3,480|22|122|417.9|
|Accident|206|2,060|13|105|287.9|
|合计|846|8,460|54|316|750.8|

三名独立教师均使用 tokenizer 预检。首轮正式提交通过率 100%，正式返工率 0%，843 对段内相邻标签中完全重复 0 对。计数通过不代表驾驶解释经逐帧人工确认。合计秒数是首段开始至末段结束的墙钟时间，含验收和调度，教师累计用时 1,010.1 秒。三次教师会话累计输入 10,504,192 token，含缓存命中 10,216,064，输出 18,562，不计开发与主代理审查。

抽查覆盖直行、制动、前车灯光变化和绕行。两段 Accident 场景分别在 00023 和 00022 出现前车突然消失，标签在相应画面发生变化时才描述，未假定原因。抽查范围内未见明确的未来信息泄漏。详见本次运行的 `summary/report.md`、`summary/samples/` 和 `summary/metrics.json`。训练数据、原始归档与中间产物均在本地 RTRA_HOME，无远程产物。

发布后逐帧重新加载并核对了 846 张原图、同帧动作解码和决策 token。训练数组的形状与类型符合约定，数据集 849 项、摘要 17 项 SHA256 校验全部通过。本轮数据不足以代表完整 Mini，尤其缺少被倒挡规则排除的七类场景。

## 四维动作复跑

运行 `20261217T010335Z-61c19ad` 在 CPU 上重读全部十段。保持原始压缩包、帧号、同帧专家索引、tokenizer、十个决策 token 和一个动作嵌入位置不变。唯一的动作接口变更是将 `[steer, throttle, brake]` 扩展为 `[steer, throttle, brake, reverse]`。第四列为二值请求，保存在 float32 的 [T, 4] 数组中。它对应 TCP 字典中的第四个字段，不能从车速符号推导。下游读出建议前三维做连续回归，第四维单独做二分类，回写仍使用一个完整向量。此轮没有训练模型。

预处理提交为 `61c19ad`。迁移脚本提交为 `6100bd1`。导出和本次新增标注的独立计数见 `bc4501d`。可在 `a9f6330` 上复现整条链路。旧三维版本保留于上方记录的独立目录，原有隔离规则和结果仅对该版本适用。

- `reuse_labels.py` 仅在四维任务初始化后、开始标注前使用。它校验已发布三维数据的校验清单、原图哈希、帧号、专家索引、车速、原控制量、标签和 token ID，确认新第四列全为 0 后复用完整片段。旧运行的标注日志和数据均保持原样。
- `check_reverse.py` 从新版本的标准化帧和控制差异记录中输出倒挡请求与当前、下一帧实际控制标记的对照表。下一帧信息只用于离线检查。

```bash
export RTRA_HOME="${RTRA_HOME:-$(cd .. && pwd)/rtra-vla-artifacts}"
uv sync --locked
uv run scripts/download_mini.py
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
uv run scripts/prepare_data.py "$RUN_ID"
uv run scripts/prepare_annotation.py "$RUN_ID"
# 有已校验的原始三维运行时，可复用其三段，否则按共享 skill 标注全部十段
uv run experiments/001-data-pipeline/reuse_labels.py 20261216T225818Z-aea3f7d "$RUN_ID"
# 按共享 skill 独立标注 pending 片段并审核所有片段，保存抽查说明与可获取的 Teacher 用量
uv run experiments/001-data-pipeline/check_reverse.py "$RUN_ID" >> "$RTRA_HOME/runs/001-data-pipeline/$RUN_ID/summary/review.md"
uv run scripts/export_dataset.py "$RUN_ID"
(cd "$RTRA_HOME/datasets/bench2drive/$RUN_ID" && sha256sum --quiet -c SHA256SUMS)
(cd "$RTRA_HOME/runs/001-data-pipeline/$RUN_ID/summary" && sha256sum --quiet -c SHA256SUMS)
```

### 四维结果

运行状态为 `success`。原始 10 段全部交付，排除首尾未配对记录共 20 条，无内部跳帧或隔离。新标注 7 段 1,439 帧，复用 3 段 846 帧，共 2,285 帧、22,850 个 Student token。与原三维版本相比，配对帧覆盖率从 37.0% 提高到 100%。本轮新增教师墙钟时间 863.5 秒，累计 1,931.6 秒，Codex 总计 18,114,636 token，含 17,539,712 个缓存命中输入 token。历史教师用量另列于报告。

整套数据首轮正式通过 2,284 帧，ConstructionObstacle 第 00020 帧重写一次通过。段内连续重复共 32 / 2,275 对，均在 ControlLoss。逐条对照固定 TCP 字典后，2,285 个动作均能由同帧原始索引复原。四个字段与同帧 anno 对比有 1,372 帧至少一维不同，未使用 anno 替换专家指令。新发布的 2,288 个文件和摘要的 15 个文件均通过 SHA256 校验，原三维数据也重新校验通过。

倒挡请求共 23 帧。索引 30、31、35 分别为 6、3、14 帧。对应同帧 anno.reverse 均为 0，下一帧有 20 个为 1。第四维按专家请求监督。该对照不能证明车辆实际倒行或选挡动机。正例约为 1.01%，常数预测前进挡也有约 98.99% 准确率。建议验证时报告倒挡精确率和召回率。23 个正例中有 18 条决策原文含 reverse，2,262 个负例中为 0 条，给定标准标签的动作预测与模型自行生成决策的表现需分开报告。
