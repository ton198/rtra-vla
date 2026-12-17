# 002 · 固定推理预算下的联合监督微调

本实验验证 Qwen3-VL-2B-Instruct 在 Bench2Drive 上生成 10 个英文 token 后预测四维驾驶动作的能力。范围限于离线录像回放。训练和评估的上一帧动作均取自专家，模型生成的控制不会改变后续图像。没有闭环、安全性或提示词改善收敛的结论。

## 数据和输入

`train.toml` 固定四份发布数据、随机种子、任务提示和超参数。强化意图版 Mini 和 Base 1 至 3 先按 clip_id 去重检查。按 SHA256("42:" + clip_id) 从小到大取前 10 段验证，其余 90 段训练，保留切分清单和各发布版本的 SHA256SUMS 摘要。训练 22,876 帧、2,896 窗口，验证 2,709 帧、343 窗口。验证集参与选模，Mini 也曾用于选择标注提示词。

按原始帧号连续切非重叠 8 帧窗口，保留尾窗。每窗一个英文 system 提示。每帧 user 输入 512×288 的前视图与带符号、两位小数的 m/s 车速，assistant 位置直接拼接标注的 10 个 decision_ids、一个专家动作向量和回合结束标记。动作向量与结束标记不计入推理预算。当前专家动作只在本帧读出之后出现。Qwen 原生 M-RoPE 和 DeepStack 保留。

## 优化与选模

视觉与原语言权重冻结，语言层注意力及 FFN 的七个投影训练 rank 32、alpha 64 的 LoRA。动作头和回写层分别为 D → 1024 → 4、4 → 256 → D，激活用 SiLU。回写叠加可训练类型向量。每帧 h0 到 h9 预测 10 个语言 token，h10 读出动作。联合损失为平均 token CE、前三维归一化 MSE 和倒挡 BCEWithLogits 之和。按累计的有效帧数归一化梯度。AdamW 使用默认 betas、权重衰减 0.01、5% 线性预热和余弦衰减。单卡 BF16，3 轮共 543 次更新。

每轮完整验证两次输入模式。标注推理用于报告语言 CE、token 准确率与动作误差。自主生成从每窗的第一帧重新开始，屏蔽特殊和未分配 token，贪心解码并送回第 10 个 token，保留模型自己的推理历史。按各段等权的自主生成归一化 MAE 最低选模，持平取较早轮。单帧误差为 (|Δsteer| + 2|Δthrottle| + 2|Δbrake|) / 3。原量程 MAE、RMSE 按帧计，数组顺序为转向、油门、制动。倒挡阈值为 0.5，分母为零的指标记 null。重复上一动作基线仅与同样排除窗口首帧的 generated_with_history 比较。

## 复现

在已提交的对应工作树根目录运行。设置仓库外的 RTRA_HOME 和分配的 CUDA_VISIBLE_DEVICES。四份数据在 datasets/bench2drive 下，逐份用 sha256sum -c SHA256SUMS 核实。清华服务器加载项目技能列出的环境，使用项目同级 .venv。基模快照放入 models 下以固定 revision 命名的目录，可用 --model 指向同一快照。

```bash
REV=89644892e4d85e24eaac8bacfd4f463576704203
hf download Qwen/Qwen3-VL-2B-Instruct --revision "$REV" --local-dir "$RTRA_HOME/models/$REV"
hf cache verify Qwen/Qwen3-VL-2B-Instruct --revision "$REV" --local-dir "$RTRA_HOME/models/$REV" --fail-on-missing-files
uv sync --python 3.11 --locked --group train
PYTHON="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
"$PYTHON" -c 'import rtra_vla; print(rtra_vla.__file__)'
OMP_NUM_THREADS=2 "$PYTHON" -m pytest -q
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)-s42"
"$PYTHON" scripts/sft.py smoke "$ID-smoke" &&
"$PYTHON" scripts/sft.py train "$ID"
```

smoke 用一窗重复 16 步检查损失下降，验证两窗，重新载入检查点复核生成结果。正式运行目录为 $RTRA_HOME/runs/002-sft/$ID。每轮保存可训练权重、优化器、调度器和 CPU/CUDA 随机状态，检查点依赖原始基模。summary/metrics.json 的 best_checkpoint 指向最佳轮次。artifacts/epoch-N.jsonl 按帧记录生成、标注和动作。重启和单独验证均使用新运行 ID，配置、基模和数据切分必须匹配。

```bash
RUN="$RTRA_HOME/runs/002-sft/$ID"
"$PYTHON" scripts/sft.py train "$ID-resumed" --checkpoint "$RUN/checkpoints/epoch-1.pt"
BEST=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$RUN/summary/metrics.json")
"$PYTHON" scripts/sft.py evaluate "$ID-replay" --checkpoint "$BEST"
```
