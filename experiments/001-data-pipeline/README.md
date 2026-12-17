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

## 方案 A 全量重新标注

本轮只改变 Teacher 提示词。Teacher 仍读全片和每一帧的专家动作，依据截至当前帧的观测及先前动作跟踪风险、保留不确定性并修正判断。允许有依据的高层意图，禁止翻译或复述当前控制指令。计数、重写、四维动作、原图、时序和预览流程保持不变。提示词和运行代码见提交 `19ad51e`。旧版四维对照为 `20261217T010335Z-61c19ad`，新运行 ID 为 `20261217T013619Z-19ad51e`。均为本地 CPU 离线标注，无训练种子。

从独立 worktree 运行时将 `RTRA_HOME` 设为主仓库同级的持久化目录。使用上方「复现」的准备、分发、审核及导出步骤，以新 ID 启动，不运行 `reuse_labels.py`。每段教师独立，不提供旧标签。人工抽查记录保存在运行摘要的 `review.md`。本次运行的 `summary/comparison.html` 直接读取相对路径下的新数据集原图，需要保留本地目录结构。页面生成模板和脚本存于本次运行的 `artifacts/`。

在包含 `compare_prompts.py` 的工作树中，校验两份发布数据后运行以下命令。对照工具只读已发布版本。它要求 Mini 十段全部交付，校对清单的图像哈希、tokenizer、动作顺序以及逐帧非标签字段，输出汇总及逐段 JSON。题材和同一时刻的画面可以配对，独立会话仍存在生成差异。

```bash
OLD=20261217T010335Z-61c19ad
ID=20261217T013619Z-19ad51e
for version in "$OLD" "$ID"; do
    (cd "$RTRA_HOME/datasets/bench2drive/$version" && sha256sum --quiet -c SHA256SUMS)
    (cd "$RTRA_HOME/runs/001-data-pipeline/$version/summary" && sha256sum --quiet -c SHA256SUMS)
done
uv run --locked python experiments/001-data-pipeline/compare_prompts.py "$OLD" "$ID"
```

词项统计忽略大小写，完整单词每组每帧最多记一次。制动词组为 brake、brakes、braked、braking，包含前车刹车灯描述。其他控制词组为 steer 及其常见变形、throttle、reverse、gear、pedal。不确定性词组为 may、might、could、unclear、uncertain、perhaps、possibly。接句按段内连续两帧统计，前帧末尾不含句号、问号或叹号且后帧小写开头即计入。上述指标只能描述措辞，无法自动判定是否复述动作、是否有真实的判断修正或能否改善闭环驾驶。

### 方案 A 结果

本地运行状态 `success`，10 段全部独立重标，2,285 帧对应 22,850 个 Student token。无复用、无隔离，排除 20 条首尾无配对记录。数据集 2,288 项、摘要 17 项的 SHA256 校验均通过。重新从两份发布数据计算的对照结果与本次 `summary/comparison.json` 一致。

|指标|原四维版|方案 A|
|---|---:|---:|
|首次正式提交通过，预检不计|2,284 / 2,285|2,285 / 2,285|
|倒挡请求帧含 reverse|18 / 23|0 / 23|
|制动帧提及制动词|240 / 671|4 / 671|
|非制动帧提及制动词|9 / 1,614|13 / 1,614|
|其余控制词组命中|71 / 2,285|0 / 2,285|
|不确定性词组命中|4 / 2,285|87 / 2,285|
|段内相邻接句|27 / 2,275|689 / 2,275|
|段内相邻完全重复|32 / 2,275|0 / 2,275|
|十段教师累计秒数|2,941.7|3,612.3|
|十段教师累计输入，含缓存|28,584,129|39,060,908|
|其中缓存命中|27,755,776|38,154,624|
|十段教师累计输出|53,261|61,418|

方案 A 标注墙钟耗时 1,675.2 秒，包含首段验收和调度。原四维版复用过三段，累计用量包含原始教师会话，跨运行墙钟时长不宜直接比较。累计 token 包括重复上下文，不能直接推算费用。

逐条复查方案 A 的 23 个倒挡请求帧和 17 个制动词命中。没有观察到复述倒挡指令，制动词均用于描述其他车辆及其灯光。DynamicObjectCrossing 的 00084–00087 把行人进入车道、对向车限制绕行与停车让行连起来。HardBreakRoute 的 00125–00134 区分了前车灯熄灭、可能起步和间距实际扩大。ParkedObstacle 的 00135–00150 根据亮灯位置调整了对灯色的判断。

仍有问题。ControlLoss 的 00090 只提及路面裂纹，决策相关性偏弱。HardBreakRoute 的 00244–00245 拼接后缺动词，AccidentTwoWays 的 00197–00198 多出一个限定词。已锁定标签保持原文。下一轮宜在正式提交前连读预检后改过的句子及跨页衔接。方案 A 减少了直接的控制词提示，仍可能有后见偏差。未训练 Student，未测仿真效果。

## 强化驾驶意图的方案 A

从 `14a45b1` 建立独立工作树，使用 `ac00f61` 的标注技能，保留当前动作可见和每帧 10 token。Teacher 应尽早表达有证据支持的计划，计划变化时在当帧更新，不变时允许隐含延续。正式提交前连读相邻句子检查语法及意图。采用上方全量重标流程，不复用标签。运行 ID 为 `20261217T022017Z-ac00f61`，生成与对照均在本地 CPU 进行。

### 动作信息的离线检查

先用 `compare_prompts.py` 确认三份已校验的 Mini 发布数据具有相同输入。在包含 `action_probe.py` 的工作树中按以下命令复现。输出到标准输出，逐段明细含在 JSON 中。

```bash
export OPENBLAS_NUM_THREADS=1
OLD=20261217T010335Z-61c19ad
A=20261217T013619Z-19ad51e
ID=20261217T022017Z-ac00f61
for version in "$OLD" "$A"; do
    uv run --locked python experiments/001-data-pipeline/compare_prompts.py "$version" "$ID"
done
for version in "$OLD" "$A" "$ID"; do
    uv run --locked python experiments/001-data-pipeline/action_probe.py "$version"
done
```

- 每折留出一整段，其余九段拟合带截距的多输出岭回归，平方误差求和，固定 L2 系数 10，截距不惩罚。十折留出的预测拼接后统一计算指标。每个版本独立拟合，用同一套参数。结果是小样本探索，未做超参搜索。
- `state` 使用当帧速度除以 10、与上帧的速度差和上一帧四维专家动作。每段开头历史和速度差置零。`state_text` 额外加入当帧英文词是否出现以及过去四帧的词出现率，缺失历史按零处理。英文词由连续小写字母组成，先统一转小写，仅保留训练折至少三帧出现的词。
- 回归目标是完整四维同帧专家指令，前三维在范围内裁剪后统计平均绝对误差（MAE，越低越好）。制动与倒挡请求另用未裁剪分数计算平均精确率（AP，越高越好），同分并列，无正例时为 null。`changed` 只统计与上一帧任一控制分量不同的帧，排除每段首帧，不单独拟合。
- 此检查只能衡量给定标准文本时的线性可预测性。Teacher 能看当前动作，原版常直接提及控制指令。探针无图像，不建模语序，不包含 Student 的隐状态、生成误差和闭环反馈，无法用它推断真实动作头性能。三版均有完整片段预览，无法排除后见偏差。

### 强化意图的结果

运行状态 `success`。独立重标 10 段 2,285 帧，22,850 个 Student token，首次正式提交均通过，无复用或隔离。排除 20 条无配对边界记录。标注墙钟 2,225.9 秒，十位教师累计 4,883.3 秒，输入 49,755,337 token（含缓存命中 48,900,608），输出 70,984 token。每个版本的数据及摘要已通过 SHA256，新数据集 2,288 项，新摘要 25 项。使用 `6d02dac` 从三份发布数据重新计算的三组动作诊断和两组词项对照与归档一致。

|输入|转向 MAE|油门 MAE|制动 MAE|制动 AP|倒挡 AP|
|---|---:|---:|---:|---:|---:|
|仅状态|0.0829|0.3204|0.3306|0.6217|0.0105|
|状态与原四维版|0.0823|0.1839|0.1550|0.9669|0.7892|
|状态与方案 A|0.0986|0.3193|0.3346|0.5980|0.0183|
|状态与强化意图版|0.0970|0.3079|0.3224|0.6316|0.0571|

仅看控制变化的 993 帧，方案 A 到强化版的油门 MAE 从 0.3834 降到 0.3728，制动 MAE 从 0.4112 降到 0.3936。全部帧中，油门和制动均在 8 段改善，在 ConstructionObstacle 和 VehicleTurningRoute 退步。转向 MAE 仍高于仅状态的对照。23 个倒挡请求中，使用 reverse 的帧数依次为 18、0、0。相邻接句为 27、689、1,097 对，共 2,275 对。直接复述动作的原版在给定标准文本时最容易读出控制，实际自行生成时的表现尚未验证。

每段选取首次连续三帧制动的起点，以及首次从近乎静止恢复连续三帧给油的起点。只读当帧与前四帧，能判断相应纵向计划的事件从方案 A 的 5/16 增至 14/16。属小样本非盲判读。DynamicObjectCrossing 00058 和 VehicleTurningRoute 00054 仍未读出明确的减速意图。OppositeVehicleTakingPriority 00090–00096 对限速牌单位的判断未经验证。当前证据支持保留强化版本用于后续对照，不能据此认定闭环收益。

本地运行 `summary/` 下的 `comparison.html` 并排展示原图与三版标签，依赖数据集相对路径。`intent-review.md` 与 `intent-windows.txt` 保留事件选取和具体文本。`probe.md` 与 `paired.json` 提供完整评分和固定留出预测的整段重采样结果，种子 42，抽样 10,000 次。辅助脚本和页面模板在本轮 `artifacts/` 下。没有远程产物。
