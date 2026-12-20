# 000 · 从 CARLA 学习车辆控制策略

目标是先训练能提供闭环示范的特权规划器，再单独验证前视学生。参考 [Think2Drive](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06129.pdf) 的特权观测、模型内策略优化与课程。000 使用低维状态、显式路线几何与学习的车辆响应；未复现 Dreamer 的视觉潜空间或原论文的动作表。独立初始化两个 32×32 隐层的 MLP。该规划器独立训练，模型实现在 [expert](../../src/rtra_vla/expert/) 下。

## 短课

[训练配置](../../configs/expert/train.toml) 固定预算，从[共享课程](../../configs/course.toml)读取场景、速度和通过判据。本实验无需下载模型。CARLA 每 100 毫秒执行一次命令。初始化时以随机分段控制真实驾驶两种车辆，记录速度、加速度、轮角控制、纵向控制和偏航变化。每五个完整回合留出一个检查模型误差。在其余数据上拟合鲁棒线性基函数模型，预测下一步加速度和偏航变化。感知、车辆角度和测距来自当前仿真帧。

策略优化将梯度穿过拟合的模型，随机化抓地、坡度、转弯半径、初始状态和前车减速。先短时巡航，后增加时域和动态目标。转向策略使用左右镜像约束；纵向网络输入含速度及加速度、上一步动作、车辆类型、前车速度和净距，以及基于距离和相对速度的接近限速。目标是跟踪速度和路线，保持间距并减少控制变化。单个带符号的纵向动作映射为互斥油门和制动，固定前进挡。该实现适用仿真研究，未验证实车使用。

在训练道路上用 Tesla 实跑各候选策略，按达标、碰撞、离道、每步回报、控制变化和超速排名。锁定后，对两车分别做共享课程的四路验收及附加诊断。附加诊断包括左右各偏移 0.55 米并朝外偏航 4 度、移动前车及第 27 步开始全制动的前车。所有固定诊断均执行，逐项报告，未过关时后续诊断不算晋级。全程禁止模型读取场景 ID 和未来前车动作。这里测量的是带特权信息的低层控制，不与 RGB 结果或 220 条 Bench2Drive 路线混算。

## 复现

Linux 上设置仓库外 RTRA_HOME，解压 CARLA 0.9.16 到独立 CARLA_ROOT，将其 DefaultEngine.ini 中 GameDefaultMap 和 ServerDefaultMap 的默认城镇改为 Town03，分配独立 PORT。用 3.11 和锁定依赖。无相机运行使用 CPU，避免额外指定 Low 画质。

```bash
uv sync --python 3.11 --locked --group train --group sim
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$CARLA_ROOT/CarlaUE4.sh" -nullrhi -nosound -unattended -nosplash -RenderOffScreen \
  -carla-rpc-port="$PORT" -RPCThreads=2 -StreamingThreads=2 -SecondaryThreads=2 -nothreading
# 在另一终端，确认相同的环境和专用端口
ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)-s42"
.venv/bin/python scripts/train_expert.py "$ID-smoke" --port "$PORT" --smoke
.venv/bin/python scripts/train_expert.py "$ID-train" --port "$PORT"
```

输出在 `$RTRA_HOME/runs/000-planner/<ID>/`。checkpoints/policy.npz 为仅需 NumPy 的已选择权重，按步候选保存在同目录。artifacts/transitions.npy 列顺序见 identify.py，逐回合 JSONL 包含帧号、状态、控制回执和结果。summary/metrics.json 保存动力学、训练、选模和评测信息。

## 车辆响应校准

初次训练 `20261218T125417Z-ff2532a-s42-train` 使用提交 `ff2532a`，先以 `20261218T125351Z-ff2532a-s42-smoke` 跑通。9,663 个真实状态转移中 7,810 个用于拟合，1,853 个用于检查。单步速度绝对误差 0.119 m/s，保持当前速度为 0.255 m/s。训练道路选择第 200 次更新，18/18。Tesla 直行、16 米停车和 13 米停车各 4/4，Lincoln 依次 0/4、4/4、4/4。两车跟车与急停各 4/4，左、右纠偏 Tesla 各 3/4，Lincoln 分别 3/4 和 2/4。没有碰撞、离道或油刹冲突。Lincoln 在短直道末端刹车过重。

第二阶段固定神经网络。[校准配置](../../configs/expert/refine.toml) 指定原始权重与校验值。在每种车上用交叉熵方法搜索响应速度、加速度系数、误差增益、偏置、停车余量与阻尼。每代在同一条训练路上重置每个候选八次，加入 9 m/s 巡航与长时扰动。按成功数、安全事件、每步回报与踏板变化综合选择。四条验收路复用于对照，后续新路线另行报告。

```bash
.venv/bin/python scripts/train_expert.py "$ID-refine-smoke" --port "$PORT" --refine-config configs/expert/refine.toml --smoke
.venv/bin/python scripts/train_expert.py "$ID-refine" --port "$PORT" --refine-config configs/expert/refine.toml
```

提交 `11ec685` 的小样本 `20261218T130044Z-11ec685-s42-refine-smoke` 和完整运行 `20261218T130117Z-11ec685-s42-refine` 均已完成。完整搜索每车 6 代 × 12 个候选 × 8 回合。校准后两车各 28/28，等于每项四路全过，未碰撞、未离道。直行末速 Tesla 4.83–4.85 m/s、Lincoln 4.90–4.92 m/s。两种静止前车场景的最终净距合并范围 2.13–2.52 米。逐一检查训练与验收合计 52,272 个模拟器回执，连续帧、动作误差和油刹互斥均符合预期。归档权重 `checkpoints/policy.npz` 的 SHA256 为 `770d5c667763e0ff464724bd9dac7071bcaec7559b54784a6173f216822d2edc`。

四条验收道路均来自 Town03，场景复用相同的几何和初速度，56 次复位不能当成 56 条独立路线。方向、交通参与者和红绿灯泛化交给城市路线实验检验。
