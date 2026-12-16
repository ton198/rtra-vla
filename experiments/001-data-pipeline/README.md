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
export RTRA_HOME="${RTRA_HOME:-$HOME/rtra-vla-artifacts}"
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
