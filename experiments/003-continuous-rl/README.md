# 003 · 连续推理的离线联合强化学习

本实验从 [002](../002-sft/README.md) 第 543 步出发，用专家控制误差联合训练语言 LoRA 和动作头。冻结视觉、语言原权重、LM Head、专家动作回写和独立 SFT 参考副本。A 组 γ=0，B 组 γ=0.9。两组共用 train.toml 以及 002 的数据版本、划分、图像尺寸、系统提示、动作头结构、种子 42 和梯度裁剪上限 1.0。原始 SFT 自主生成片段等权归一化 MAE 为 0.3561，标注推理为 0.3065。首阶段目标是低于 0.3561，且通过固定 SFT 模型的交叉评估检验推理文本的贡献。

## 训练约定

沿用 90 个训练片段的非重叠窗口，训练只取完整 8 帧，验证保留 10 段全部 2,709 帧。按种子和批号独立无放回抽 8 窗，批间可重复。在同一观测的冻结视觉特征上分叉，每窗 8 条推理轨迹，各帧自回归采样 10 个普通 token，温度 0.8，top-p 固定 1。读取 h10 后采 4 个动作，下一帧回写专家控制。采样动作不改变录像。

动作头前三维在 tanh 前加独立高斯噪声，标准差依次为 0.10、0.20、0.20。倒挡按第四维 logit 采 Bernoulli。记录潜变量、物理动作、含变换 Jacobian 的联合 log 密度。奖励为前三维归一化 MAE 的相反数再扣除 0.1 倍倒挡错误。对候选均值按时间折扣，逐帧沿轨迹维标准化给文本。动作仅在同状态的候选之间标准化即时奖励。用总体标准差，分母加 epsilon，标准差不超过 epsilon 的组不计入策略项及分母。

每批两次 AdamW 更新，按轨迹小批累积。策略项分别按全批有效 token 和有效候选归一化。两项 KL 按全部有效位置平均，文本用温度缩放和屏蔽后的全词表精确正向 KL，动作用高斯与 Bernoulli 解析 KL。缓存采样与整窗 BF16 重算可能略有偏差。保留采样概率和偏差统计，在首轮更新前用相同整窗路径固定旧概率作为两轮裁剪分母。动作梯度也传入 LoRA。动作熵是样本负 log 密度均值，可为负。重复率统计同一轨迹相邻两帧整段相同的比例。

## 复现

从项目根目录使用锁定的 train 依赖和仓库外的 RTRA_HOME。清华环境遵循项目技能，预先校验四个数据集和固定 revision 的模型。train.toml 锁定原始 SFT 检查点路径和 SHA256，试跑还需同次训练的 artifacts/epoch-3.jsonl。先分配空闲 GPU 和唯一运行 ID。

```bash
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)-s42"
"$PYTHON" scripts/rl.py smoke "$ID-smoke" --gamma 0.9
"$PYTHON" scripts/rl.py train "$ID-A" --gamma 0
"$PYTHON" scripts/rl.py train "$ID-B" --gamma 0.9
```

试跑用两批各 2 窗，验证首个批次的 16 窗，与 002 原逐帧记录比对，验证第一批重载后继续训练，并走完交叉评估。正式训练 100 批，每 25 批完整贪心验证，选择自主生成 MAE 最小的批次，平局取较早批。每次运行独占 `$RTRA_HOME/runs/003-continuous-rl/$ID-后缀/`。验证批保存 checkpoints/batch-N.pt，其余批更新 latest.pt，恢复时选批号最大的完整文件。使用同一 gamma 和新 ID，追加 `--resume "$PREV/checkpoints/latest.pt"` 或指定验证检查点。保留来源运行及 002 基线。运行中的 summary/metrics.json 仅作进度，终态以 run.json 和校验清单为准。

## 诊断

artifacts/rollout-N.pt 保存训练样本，batch-N.jsonl 保存逐帧生成与标注，diagnostics.jsonl 保存最佳轮逐帧对照。summary/metrics.json 的 diagnostics.scores 使用文本来源在前、执行模型在后的命名。rl_sft 和 sft_rl 重放同一来源的完整推理前缀，另在同一 h10 上互换动作头。no_history 删除全部既往推理并压紧位置，shuffled 在先前帧内无固定点置换，均从头构建上下文再生成本帧。no_current 用保留完整历史时的 h0，属于未经专门训练的 K=0 诊断。

paired 中差值为前者减后者，正值表示后者更好。移除和打乱对照分别只计至少有一帧、两帧历史的样本。按片段配对，有放回抽 10,000 次取均值的 2.5% 和 97.5% 分位。验证集参与选模，区间只描述这些片段。历史带来收益仍需控制新增证据和早期推理内容才能判断持续计算。离线指标不能推断闭环表现。
