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

## 首轮实测

训练使用提交 `b304e2b`、种子 42，在清华单张 A100 80 GB 上完成。先按上方命令运行 smoke，再运行 train。原始 run ID 仅用于查询，复现要分配新 ID。

| 运行 ID | 提交 | 结果 |
| --- | --- | --- |
| 20261217T210412Z-bffbdcf-s42-smoke | bffbdcf | 16 步试跑通过 |
| 20261217T210455Z-bffbdcf-s42-train | bffbdcf | 第 110 步日志后，工作进程共享原窗口张量耗尽文件描述符，未到首次验证，无检查点 |
| 20261217T211200Z-b304e2b-s42-smoke | b304e2b | 批次只返回所需张量和标量元数据。单窗口 16 步联合损失从 5.0359 降到 0.6148，重载后生成指标一致 |
| 20261217T211243Z-b304e2b-s42-train | b304e2b | 从基模重新训练 543 步，用时 34 分 19 秒，三轮均完成验证 |
| 20261217T214814Z-b304e2b-s42-evaluate | b304e2b | 按上方 evaluate 命令在独立进程重载最佳轮，全部指标及 2,709 行预测文件的 SHA256 与训练时一致 |

总参数 2,165,029,124，可训练 37,497,092。每轮训练 22,876 帧，验证 10 段 2,709 帧，未排除验证帧。表中 CE 和 token 准确率均在标注前缀下计算。动作 MAE 采用各段等权的归一化值。

| 步数 | 验证 CE | token 准确率 | 标注推理 MAE | 自主生成 MAE | 自主生成 MAE，仅有历史帧 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 181 | 2.3387 | 43.20% | 0.3669 | 0.4035 | 0.3993 |
| 362 | 2.2665 | 44.59% | 0.3404 | 0.3976 | 0.3923 |
| **543** | 2.2828 | 44.53% | 0.3065 | **0.3561** | **0.3481** |

选中 `checkpoints/epoch-3.pt`。全部帧自主生成的原量程 MAE 为 [0.0830, 0.2607, 0.2434]，RMSE 为 [0.1213, 0.3785, 0.4058]。倒挡 21 个正例未命中，1 次误报。给定标注推理时倒挡命中 2 个，预测 3 个。

**同帧对照**　在 2,366 个有历史的帧上，重复上一专家动作的归一化 MAE 为 0.3612。模型降低 3.61%，按帧统计的油门和制动绝对误差下降，转向误差上升。10 段里仅 4 段改善，主要收益来自两段 ParkingCutIn。以基线减模型为正向差值，按片段配对 bootstrap 的 95% 区间为 [−0.0263, 0.0581]。复算时按验证集顺序取 repeat_previous 和 generated_with_history 的 by_clip 差值，用 numpy.random.default_rng(42) 有放回抽取 10,000 组各 10 段，取组均值的 2.5% 和 97.5% 分位。该区间只描述这批选模数据的波动，尚不足以确认稳定提升。

**误差示例**　查看 `artifacts/epoch-3.jsonl` 前 8 行可连读 ParkingCutIn_Town12_Route1311_Weather1 的首窗。第 0 帧标注为 “The lane looks open. I'll start forward.”，模型生成 “The dark car is passing the parked white one.”。专家油门为 1、制动为 0，模型在自行生成推理后预测油门 0.013、制动 0.943，换用标注推理后对应 0.969、0.003。全部窗口首帧按段等权的自主生成 MAE 为 0.4110。验证结果无法分离历史效应与窗口首帧本身的难度。

## 从已完成的训练继续

仅在原计划已经训练完时使用下方扩展参数。加载权重、AdamW 动量与步数、随机状态和历轮选模记录，按累计轮号确定数据顺序。新一段的峰值是原始配置中两个学习率分别乘以 lr-scale。按新增步数重算预热与余弦衰减，保留原划分和每轮全量验证。summary/schedule.json 记录当前阶段，summary/metrics.json 跨阶段选模，旧检查点仍位于原运行目录。若追加阶段中断，按上面的普通恢复命令从最近完整轮恢复，省略两个扩展参数。

```bash
PREV="$RTRA_HOME/runs/002-sft/20261217T211243Z-b304e2b-s42-train"
NEXT="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)-s42-train"
"$PYTHON" scripts/sft.py train "$NEXT" --checkpoint "$PREV/checkpoints/epoch-3.pt" --extend-epochs 3 --lr-scale 0.2
```

### 续训结果

提交 `b8fc1d2` 的试跑 `20261217T215655Z-b8fc1d2-s42-smoke` 从上一试跑的第 16 步继续到第 32 步，检查点重载通过。正式运行 `20261217T215739Z-b8fc1d2-s42-train` 使用上面的续训命令，从第 543 步继续到 1086 步，单张 A100 用时 34 分 09 秒。验证集仍是相同的 10 段、2,709 帧，三轮均无缺失。语言 CE 使用标注前缀，动作 MAE 采用各段等权的归一化值。

| 步数 | 训练动作 MSE | 验证 CE | 标注推理 MAE | 自主生成 MAE | 自主生成 MAE，仅有历史帧 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 543 | 0.1819 | 2.2828 | 0.3065 | **0.3561** | **0.3481** |
| 724 | 0.1744 | 2.2897 | 0.3255 | 0.3910 | 0.3841 |
| 905 | 0.1487 | 2.3166 | **0.3013** | 0.3692 | 0.3636 |
| 1086 | 0.1222 | 2.3350 | 0.3018 | 0.3620 | 0.3543 |

继续选用原运行的 epoch-3.pt。训练动作 MSE 持续下降，验证语言 CE 持续上升，符合过拟合迹象。第 1086 步的自主生成 MAE 比第 543 步高 0.00585，4 段改善、6 段回退。对两轮 generated.by_clip 按上文方法配对重采样，末轮减第 543 步的 95% 区间为 [−0.0067, 0.0173]，不能断言稳定退化。仅有历史帧的重复动作基线仍为 0.3612。末轮倒挡在标注推理下命中 7/21，自主生成命中 0/21、误报 5 次。单靠继续拟合同一批监督样本未提高自主生成选模指标。
