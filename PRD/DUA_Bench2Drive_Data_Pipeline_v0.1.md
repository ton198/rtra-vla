# DUA｜Bench2Drive 逐帧决策标注计划

**v0.1 · 2026-12-16 · 仅规划数据管线**

目标是把每段专家驾驶记录转换为按时间排列的训练样本。Teacher 一次看完整段前视图、自车状态和对应的专家动作，围绕连续的驾驶问题逐帧写出英文推理片段。Agent 用 Student 的 tokenizer 计数，每帧严格 10 个 token。动作保留原始数值，不由 Teacher 重新生成。

## 1. 先约定训练样本

$$
\tau^*=[O_1,C_1^*,A_1^*,\ldots,O_T,C_T^*,A_T^*],
\qquad |C_t^*|=10.
$$

| 字段 | 首版约定 |
|---|---|
| $T$ | 片段实际有效的观测与动作配对数。150 帧仅为示例，不补帧、不固定截断 |
| $O_t$ | 当前前视图 rgb_front 和同步车速。标识与时间戳用于对齐 |
| $C_t^*$ | 本帧新增的推理片段，可接续或修正之前的判断。保存文本和 10 个 Student token ID |
| $A_t^*$ | 同帧 `expert_assessment` 动作索引查表得到的专家指令，顺序固定为 **[steer, throttle, brake, reverse]**，形状为 $[4]$ |
| Student | Qwen/Qwen3-VL-2B-Instruct，锁定 tokenizer 版本与文件哈希 |
| Teacher | 能接收完整有序多图输入及结构化输出的多模态模型，具体型号待定 |

**一个片段的量级。** 150 对观测与动作对应 150 条标签、1,500 个决策 token 和一个 $150\times4$ 的动作矩阵。JSON、帧号、视觉输入和动作嵌入均不计入决策预算。Teacher 自身的输入输出 token 用量需另外统计。

## 2. 执行顺序

~~~mermaid
flowchart TB
    I[索引原始片段] --> P[按帧配对图像、车速与专家动作]
    P --> V{配对完整且时序已确认？}
    V -->|否| Q[隔离片段并记录原因]
    V -->|是| T[Teacher 读取整段并逐帧标注]
    T --> C[Agent 核对帧号与 Student token 数]
    C --> D{全部通过？}
    D -->|是| M[按原始帧号合并并导出]
    D -->|否| R{还有重试次数？}
    R -->|有| F[只请求重写问题帧]
    F --> C
    R -->|无| Q
~~~

| 阶段 | 计划工作 | 完成条件 |
|---|---|---|
| 1 · 选片 | 从官方 Mini 的 10 段中先选 1 段，优先包含清晰的跟车减速或转向变化 | 有来源、原始帧号和片段清单 |
| 2 · 对齐 | 按原始帧号配对前视图、车速和专家索引，查表解码 | 每个纳入的片段有唯一、连续、有序的帧对，可由索引复原动作 |
| 3 · 标注 | 先跑通单段完整请求、重试和导出 | 一个完整片段能恢复为 $T$ 个训练块 |
| 4 · 小批量 | 将同一套规则应用于 Mini 其余片段 | 所有片段都已交付或有明确隔离原因 |
| 5 · 扩量决策 | 汇总每片段实际请求量、重写率、成本和失败原因 | 依据 Mini 的消耗决定是否扩至 Base，暂不启动全量标注 |

## 3. 对齐图像与动作

**首版采用方案 C。** 以 `(clip_id, frame_id)` 为主键，保留原始帧号，按数值排序。对同一原始帧号 `f` 读取以下数据，不按目录中的文件位置配对。

| 用途 | 来源 |
|---|---|
| 当前前视图 | `camera/rgb_front/{f}.jpg` |
| 同步车速 | `anno/{f}.json.gz` 的顶层 `speed`，单位 m/s |
| 专家动作索引 | `expert_assessment/{f}.npz` 的 `arr_0[-1]`，保存为 `expert_action_index` |

按 [Bench2DriveZoo 固定版本的 TCP 动作表](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/8a08b07883f10b7d83f6bf5dd475bda91a91c50a/tools/gen_tcp_data.py#L67-L110) 解码。表中顺序为 `(throttle, steer, brake, reverse)`，保留倒挡标志并按项目顺序输出浮点向量。例如，索引 6 对应 `[0.1, 0.7, 0.0, 0.0]`，索引 35 对应 `[0.1, 0.5, 0.0, 1.0]`。Teacher、Student 动作监督和离线历史回写使用同一份解码结果。`anno` 中的控制量仅用于对齐诊断，任何帧都不以它们替代专家指令。

1. 对已确认的无配对边界记录，记下帧号和原因后排除。例如首测片段的专家帧 -1 无对应图像，观测帧 292 无同号专家记录，保留 0 至 291。其他片段按实际帧号核对。片段内部缺帧或主键重复时隔离整段，禁止跳帧拼接。
2. 验证图片可读、车速有限、时序有序。索引必须是动作表中存在的有限整数，禁止直接截去小数。steer 应在 $[-1,1]$，throttle 与 brake 应在 $[0,1]$。reverse 取 0 或 1，表示专家是否请求倒挡。不得根据车速、实际运动方向或 anno 改写。无效记录保留原值并隔离。
3. 当前专家索引和解码动作均不得进入 Student 当前观测。动作头读出后才回写该帧专家动作，供后续周期使用。

## 4. Teacher 请求设计

按原始时间顺序交错发送每帧的标识、图像、车速和动作。Teacher 能看到整个片段，包括未来帧。先确认所选服务的图片数量、图像清晰度、上下文及输出容量。若整段放不下，优先选择容量合适的模型。备选方式是先按连续子段生成全片事件摘要，再携带摘要和相邻帧分段标注，记录标注模式，不能静默抽帧。

**跨帧持续推理。** 每帧用 10 个 token 推进与当前动作有关的判断，可以承接上一帧未完成的思路，无需每帧重述完整的动作和理由。例如，先注意到路口有横向来车，车辆被遮挡时保留对行驶方向的不确定性，重新看见车辆后再根据运动方向确认或推翻先前判断。证据未变时可以维持原判断。

**证据截至当前帧。** Teacher 可以通读全片。写第 $t$ 帧时，只用截至该帧的观测和此前的动作支持判断。当前专家动作用来明确需要解释的决策，不能单凭它反推尚不可见的原因。例如，遮挡期间可以提醒注意盲区，不能因为后来有行人出现就断言盲区里有行人。首版通过提示词引导这一点，沿用首段人工抽查，不增加逐帧语义验收或自动拒收条件。

### 首轮和重写共用的提示词

每次请求先发送以下规则，再追加对应轮次的任务。分段标注和重写时同样适用。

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

### 首轮提示词草案

~~~text
Review the entire driving clip before labeling. Each frame contains a
frame_id, front image, ego state, and the expert action associated with it.
The action order is [steer, throttle, brake, reverse]. The final field is a binary gear request and does not establish actual backward motion.

Follow the driving situation in chronological order. Return one fragment
for every requested frame_id.
~~~

### 重写提示词草案

~~~text
Return replacements only for the listed frame_ids. Use the previous
fragments and measured token counts where available. Preserve supported
judgments and their degree of uncertainty. Keep the reasoning coherent
with neighboring fragments without moving later evidence into earlier
frames. Leave all locked fragments unchanged and omit them from the reply.
~~~

## 5. Agent 校验与返工

**程序计数校验长度。** 对最终保存的 decision 字符串单独编码，禁用自动特殊 token、截断与 padding。统一去除首尾空白后再计数，保留内部空格和标点，不把 JSON 引号、帧号或换行计入。训练时直接拼接已验证的 ID，防止整段文本重分词改变边界。

$$
I_t=\operatorname{Encode}_{\rm Student}(C_t^*,\ \mathrm{add\_special\_tokens=False}),
\qquad \operatorname{len}(I_t)=10.
$$

- 首轮检查可解析性、帧号集合、重复项、空值、非法特殊 token 和长度。只通过帧号合并，不能靠返回顺序配对。
- 锁定已通过的标签。将失败帧号、原文、实测长度、目标长度和相邻已通过的标注反馈给 Teacher，保留原始图像与动作上下文。新回复不得覆盖已锁定帧。
- 建议首轮后最多重写 3 轮。整份响应损坏时重新请求未确认帧。达到上限仍失败则保留中间结果并隔离整段，之后可断点续标。禁止硬截断、补虚词或跳过失败帧拼接历史。
- 首段人工抽查动作变化前后、正常巡航和重写过的连续帧。先只看截至当前帧的上下文，判断标签是否提前引用未来信息，再向后查看推理是否随证据更新、重写前后是否连贯。抽查只用于发现问题和改进提示词，无法保证所有标签都符合因果约束。

## 6. 交付给训练端

建议每个完整片段一行 JSONL。下面是其中一帧的示意，动作由所列专家索引解码，决策 ID 对应所列英文标签。

~~~json
{
  "frame_id": "00042",
  "rgb_front": "clip_001/camera/rgb_front/00042.jpg",
  "speed_mps": 8.96,
  "decision": "Hold lane and slow for the braking vehicle ahead.",
  "decision_ids": [47427, 21272, 323, 6301, 369, 279, 72488, 7310, 8305, 13],
  "expert_action_index": 0,
  "action": [0.0, 0.0, 1.0, 0.0]
}
~~~

| 计划产物 | 内容 |
|---|---|
| manifest.jsonl | 片段来源、原始帧范围、排除的边界帧与原因、时间基准、专家动作来源、动作表提交号、动作顺序及模型版本 |
| accepted.jsonl | 每段有序 frames 数组，保留图片路径、车速、决策文本与 ID、专家动作索引及四维专家指令 |
| retries.jsonl | 请求批次、帧号、每轮 token 数、失败原因和最终状态 |
| rejected.jsonl | 待补齐片段、问题帧及隔离原因 |

Student 训练时按观测、10 个决策 ID、一个动作嵌入的次序排列。用第 10 个决策 token 处理后的隐状态预测当前四维动作，再写入专家动作。日志中控制量保留原量程，训练端统一归一化一次。Teacher 使用全片的信息只进入离线标注环节，标签属于事后解释，不能视作专家真实思维记录。

**本阶段完成标准**　纳入交付的每段均满足原始配对数、标签数和四维动作数相等，每个主键只出现一次，所有决策长度恰好为 10，标签与动作按原始顺序可追溯。当前只制定计划，不下载数据、不调用 Teacher、不实施训练或模型评测。

## 数据与接口依据

- [Bench2Drive 官方仓库及 Mini 清单](https://github.com/Thinklab-SJTU/Bench2Drive) · [标注字段说明](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/docs/anno.md)
- [CARLA 0.9.15 VehicleControl](https://carla.readthedocs.io/en/0.9.15/python_api/#carlavehiclecontrol)
- [Qwen3-VL-2B-Instruct tokenizer 固定版本](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/tokenizer.json)
