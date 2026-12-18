# 008 · 003-A 通过 CARLA 在线学习前视控制

## 目标与边界

保留 003-A 的推理方式与感知输入，在实时闭环中学会 006 已掌握的低速控制。相机策略只能读取当前前视 RGB、速度、历史图像、历史推理和实际执行动作。仿真状态单独供教师和计分使用。沿用 005 的六条训练路和四条验收路、10 Hz、16 步直行和两种 30 步停车关卡。每关要求至少 3/4 成功并且没有碰撞或离道。后续诊断即使未晋级也全部记录。

train.toml 锁定原始 003-A 的配置来源、006 的权重、混合概率和更新预算。每次决策按原有 8 帧滑窗解码 10 个原生 token，使用 h10、原动作、速度、前一时刻实际控制以及当前和约 0.3 秒前的 RGB 裁剪预测修正量。历史不够时使用最早可见帧。控制头在反双曲正切空间修正转向及油门减制动，反变换后正负分配给互斥踏板并固定前进。训练新动作头、卷积编码器和融合层，冻结 003-A 的 LoRA、原动作头及动作回写。辅助目标为前车出现、距离变换、前车速度、横向误差和航向误差。

在 CARLA 中执行三轮 DAgger。每步先生成学生动作，然后教师在同一状态给出参考。第一轮由教师驾驶，第二轮在采集前独立抽取 35% 的概率交给教师，第三轮由学生驾驶。所有步都写回仿真实际回执。每轮只从本次训练道路上已收集的特征与标签中采样，更新后由学生独立在前两条训练道路上选模。排序依次考虑安全事件、成功次数和含动作变化惩罚的平均回报。验收单独加载被选中的参数，教师在验收中只能做旁路记录，任何教师接管均触发报错。该试验测量前视短课程，不与特权路线基准混算。

## 复现

使用带 NVIDIA Vulkan 的 CARLA 0.9.16 专用进程，初始地图设为 Town03。设置仓库外 RTRA_HOME，安装锁定的 train 和 sim 依赖，按配置放置 002、003-A 与 006 检查点及原始 Qwen 快照。PYTHON 指向该环境的 Python 3.11，GPU 是实际选择的可用设备，PORT 为专用端口。

```bash
export CUDA_VISIBLE_DEVICES="$GPU" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json SDL_AUDIODRIVER=dummy
"$CARLA_ROOT/CarlaUE4.sh" -nosound -RenderOffScreen -quality-level=Epic \
  -graphicsadapter="$GPU" -carla-rpc-port="$PORT" -unattended -nosplash
# 另一终端沿用相同变量，每次使用独立运行 ID
ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)-s42"
"$PYTHON" scripts/learn_visual.py "$ID-smoke" --port "$PORT" --smoke
"$PYTHON" scripts/learn_visual.py "$ID-train" --port "$PORT"
```

在 `$RTRA_HOME/runs/008-visual/<ID>/` 下，summary/ 保存摘要、摘要校验、设备和数据来源，checkpoints/student.pt 保存新动作头及优化器、两个父权重指纹，完整恢复还需 003-A。artifacts/ 下按轮隔离记录，普通 JSONL 包含指令、回执和单独的教师动作，带 student 后缀的文件包含对应帧的 10 个 token、原动作、学生输出和窗口长度。小样本把两关缩减为 5 步，仅用于测试调用链。

## 延伸到动态跟车和偏航恢复

advanced.toml 从基础课程在训练道路选出的动作头继续。先核对动作头、003-A、006 教师的校验值。重建 AdamW 和经验池，使用相同六条训练道路。每轮重新采集基础三项、左右偏航恢复、动态跟随及前车急停，接管概率为 85%、25%、0%，每轮优化 950 步。选模仅用前两条训练路的七项独立重置。四条验证道路复用基础课程分组，适合比较迁移效果，不能当作一次独立的新道路抽样。基础课程和动态课程都留存每步动作与实际回执。延伸运行另存训练特征，验证时只保留前视相机序列用于复核，不进入经验池。

```bash
.venv/bin/python scripts/learn_visual.py "$RUN_ID" --port "$PORT" --config experiments/008-visual/advanced.toml
```
