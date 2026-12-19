# 101 · 冻结原生 Qwen 的 CARLA 动作模仿

检验两个问题。只用专家动作能否训练原有两个动作接口，具体的驾驶 Skill 能否改善同等训练预算下的闭环结果。

## 模型和信息边界

`train.toml` 从 002 读取输入尺寸、窗口、原始提示词、裁剪阈值和 MLP 宽度，从 005 读取课程和道路。代码不会载入这两个配置里提及的数据集或旧权重。学生从校验后的原生 Qwen3-VL-2B-Instruct 和同种子随机初始化的动作 MLP 出发。视觉、投影、语言模型、语言头全冻结，未安装 LoRA。没有额外学生模块。006 的特权专家仅提供同一仿真状态下的动作和训练期接管。

`original` 原样使用 002 的英文提示词。`skill.txt` 是 `skill` 组的完整系统提示词。每个场景清空历史，至多保留 7 个已完成的周期，再加当前前视 RGB 和带符号车速。两组由 Qwen 贪心生成并处理恰好 10 个普通 token，屏蔽特殊和无效 ID。英语由提示词要求，未加英语词表约束。h10 经 2048→1024→4 动作解码器得到方向、油门、制动和倒挡，前 3 维 tanh 后还原物理范围，倒挡按 logit 非负触发。不做接管外的指令修正。每次确认后将 CARLA 回执通过 4→256→2048 编码器与动作类型向量写入下一窗口。仿真器按 0.1 秒同步推进，推理期间暂停。

## 训练与验收

- `demonstrate` 在 6 条训练路和 4 条留出路各采集直行、16 米停车、13 米停车。数字是前车生成点距起点的路径长度。按分区和回合保存无损 RGB、同帧专家标签、回执和摘要哈希。两个学生读取相同训练帧。留出图像只用于选模后的对照。
- `decoder` 阶段缓存 Qwen 自己生成的 h10，只训练解码器。损失是 3 维归一化 MSE 加倒挡 BCE。没有文本标签或语言损失。
- `joint` 阶段在相同示范上训练编码器、动作类型向量和解码器。按决策点重建因果序列，保留采集时生成的离散 token，重新计算历史回执嵌入和隐藏状态。梯度通过冻结语言模型传至历史动作位置，当前动作在读出之后。没有对贪心采样求导。缓存的视觉特征包含原生 DeepStack。
- `online-1`、`online-2` 分别用 35% 和 0% 的预采样专家接管概率采集新轨迹。每步先得到学生提议，记录同一状态的专家动作，实际执行值进入下一帧。每轮聚合所有训练样本，继续联合模仿。每阶段重建 AdamW。轮次、学习率、更新数、随机种子、道路、每轮上限在两组间相同。学生轨迹分化或提前终止会改变实际帧数。
- 每个阶段均在前 2 条训练路独立驾驶，按碰撞或离道的回合数最少、成功数最多、再按每步课程回报减踏板变化惩罚排序。锁定 `student.pt` 后才对四个阶段分别做留出比较。相同专家帧上重新生成 token，报告各回合等权的三维归一化 MAE。自主驾驶按 005 原判据逐关计数，遇碰撞或离道提前结束仍算失败，严禁接管。油刹同时大于零和两者同时大于 0.05 另行统计。
- 005 关卡每关至少通过 3/4 且零碰撞、零离道。停车要求末五步车速绝对值不超过 0.5 m/s、净距不超过 4 米、全程净距至少 1 米，另有最低前进距离、横向误差及峰值速度限制。所有关卡都会测试。四条道路在多个阶段复用，不能视作独立城市路线。

## 复现

准备已校验的基础模型和 006 教师。仓库外设置 RTRA_HOME，按 CARLA 0.9.16 的 Town03、Epic、独立空闲端口和 Vulkan 设备启动。每个同时运行的学生独占模拟器和 GPU。按实际映射分别填写 CUDA_VISIBLE_DEVICES 和 ADAPTER。所有 ID 使用新的 UTC 时间、当前短提交和种子。先用独立 ID 对示范及训练命令都加 `--smoke`，检验两个缩短至 8 步的场景。正式命令如下。

```bash
uv sync --locked --python 3.11 --group train --group sim
"$CARLA_ROOT/CarlaUE4.sh" -nosound -RenderOffScreen -NoTimeout -quality-level=Epic \
  -graphicsadapter="$ADAPTER" -carla-rpc-port="$PORT" -unattended -nosplash
# 在另一个终端设置相同的项目环境和 PORT
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
DEMO="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)-s42-demo"
"$PYTHON" scripts/imitate.py "$DEMO" --port "$PORT" --variant demonstrate
for variant in original skill
do
  ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)-s42-$variant"
  "$PYTHON" scripts/imitate.py "$ID" --port "$PORT" --variant "$variant" --demos "$DEMO"
done
```

`$RTRA_HOME/runs/101-frozen-driving/<ID>/summary` 记录生效参数、版本、场景、选模、指标和校验。每阶段的 `checkpoints/<阶段>.pt` 保存两侧动作参数、优化器、提示词、模型版本及随机状态，推理还需原版基础模型。 `artifacts/` 中每个场景的 JSONL 记录帧、命令、标签、回执、终点和学生生成信息，NPY 保存 uint8 RGB。

## 踏板诊断

两个独立对照都保留训练时的四维动作头、动作编码和 Qwen。训练及主结果原样提交动作头输出。`net` 仅在模型输出之后取油门减制动，正负部作为两个互斥踏板，保留方向和倒挡。这个映射丢弃踏板共同分量，CARLA 的实际响应需要实测。

1. `trace_replay.py` 在两条训练直路上固定单训解码器时的指令序列，再用 CARLA 0.9.16 Town03 无渲染重置。依次原样重放、去掉制动、去掉转向和使用互斥踏板。同步重放专家控制作为参考，记录每步车速及原始回放误差。它只度量物理响应，无法反映学生看到新图像会如何操作。需要先将示范的 `artifacts/train/{0,6}-straight.jsonl` 和学生的 `artifacts/select-decoder/{0,6}-straight.jsonl` 按原路径回传并校验。
2. `scripts/evaluate_actuation.py` 加载指定已完成运行。重载解码器阶段，在前两条训练路比较原样控制与互斥踏板，再重载选定的学生，在四条留出路独立比较。同一次对照中使用相同的权重并检查参数哈希，每种模式重新生成 token、执行指令、回写实际回执。两条轨迹可以分化。无训练、重选或接管。分别记录原始学生提议、踏板处理后请求、提交指令和仿真回执。

```bash
# 固定序列使用独立无渲染端口，实时对照恢复原相机和 Epic 渲染
"$PYTHON" experiments/101-frozen-driving/trace_replay.py "$PROBE_ID" --port "$CPU_PORT" \
  --demo "$DEMO" --students "$ORIGINAL" "$SKILL"
"$PYTHON" scripts/evaluate_actuation.py "$EVAL_ID" --port "$PORT" --source "$STUDENT"
```

短测仅使用短测来源并加 `--smoke`。

## 相同训练预算下的优化对照

`steady.toml` 只覆盖 `train.toml` 中的初始化与学习率变化。前层与编码器仍按同一种子初始化，最后一层权重从 0 开始，四个初始 logit 为 0、−0.5、−1.5、−3。开始训练后整层都能更新。每阶段从既有峰值单独做余弦衰减，最后一步为峰值的 2.5%。训练帧和更新数、MSE 与 BCE、解码格式及评测规则保持不变。配置的 `actuation` 默认 `raw`，此对照保留原始四维输出。显式 `net` 才会在发给 CARLA 时抵消共同踏板分量。两种模式的损失和原始动作误差均使用未处理的模型输出。

沿用同一份示范。在 `scripts/imitate.py` 的学生命令后追加 `--config experiments/101-frozen-driving/steady.toml`，用新 ID 各跑 `original` 和 `skill`。每次检查实际更新数和最后学习率。也可在 `scripts/evaluate_actuation.py` 指定相同配置，按源运行 ID 恢复。

## 每帧检查当前视野的探索组

`--config experiments/101-frozen-driving/steady.toml --variant focused` 使用同样的预算、示范、原生模型和执行方式。静态 Skill 来自 `focus.txt`，包含四个按固定词表各计 10 个 token 的简短格式例句。每帧在图像之后、速度之前加一条固定英文问题，要求先辨认画面中央的主要前景物体，再说出下一步驾驶意图。这个问题在训练与推理时完全相同，未提供场景或专家信息。例句仅放在系统提示词，未用作训练标签。完整的提示词、问题、窗口长度和图像尺寸都要与恢复的 checkpoint 一致。

两条训练路上的小样本提示词检查用于决定是否值得尝试。正式比较要看四条留出路的完整闭环，不能据此认定生成文本准确，或把系统提示、例句和固定问题的影响分别归因。
