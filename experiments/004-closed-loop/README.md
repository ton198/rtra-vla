# 004 · 从 003-A 开始的 CARLA 同步闭环学习

本实验直接让 003-A 第 100 批的模型驾驶 CARLA 0.9.16。train.toml 固定起点、场景、折扣和预算。加载原始 Qwen3-VL 和第 543 步 SFT 的冻结动作回写，再恢复 A 的语言 LoRA 和动作头。冻结一份 A 用于 KL 和贪心基线。新建 AdamW，沿用 003 的学习率、温度、动作方差、裁剪、KL 权重和每组两轮更新。没有离线续训或专家动作输入。

## 运行规则

使用 Town03 的非路口短车道。将出生点按坐标与朝向排序，向前每米采一个路点，保留 40 米内无路口、路径唯一且车道宽度至少 3 米的起点。场景号整除 2 得到起点序号，奇数在前方约 13 米放一辆驻车的车。重置时先让车辆落地，再向引擎请求 6 m/s 前向速度，第一帧实测约 3.5 m/s。验证与训练使用不同的起点编号，仍在同一张地图上，不保证路段没有交叠。

每次只读取当前 512×288 RGB 与带符号车速。保留最近 7 个完整历史块，逐轮重建上下文，生成并送回恰好 10 个 token 后预测一次四维控制。CARLA 固定每步 0.1 秒，按仿真帧号接收相机图像。每次只执行一个动作，历史使用 get_control 确认值，触发超出 0.002 的控制偏差时中止，优化使用策略原始采样的概率。发生碰撞或车辆中心离开车道即终止。每回合最多 24 步，因此无法说明长时导航能力。

奖励取沿路段的前进米数，扣除 0.35 倍横向偏差平方、0.1 倍转向平方、0.2 倍油门制动乘积、0.25 倍倒挡位。前车净距按车辆中心距离减两车半长估算，低于 1 米加 1.2 秒正向车速对应距离的部分，每米扣 0.35。碰撞扣 12，驶离车道扣 6。奖励所用地图、事件、姿态和前车信息只在环境侧可见。上述系数为探索性设定。

每组从同一起点分别重置并采样四条轨迹。文本与动作共享 γ=0.95 的未来折扣回报，在同组同一时刻仍有决策的轨迹间标准化，忽略无差异组及终止后的时刻。六组分别更新，保留每组检查点。训练前后在四个固定场景贪心运行，比较碰撞、离道、进度、偏移及总回报。结果只用于验证训练链路及发现退化，不作为闭环安全或泛化结论。

## 复现

在仓库外的 RTRA_HOME 下准备原有模型、002 和 003-A 权重。使用 Linux x86_64、Python 3.11、锁定的 train 和 sim 依赖组。清华服务器使用项目技能列出的环境。为专用 CARLA 服务选择空闲端口及 Vulkan 设备，按 PCI 总线号核对 GPU 映射。不要连接其他用户运行的仿真。下载 [CARLA 0.9.16 Linux 发行包](https://github.com/carla-simulator/carla/releases/tag/0.9.16) 并解压至仓库外的 CARLA_ROOT。

```bash
uv sync --locked --group train --group sim
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
"$PYTHON" -m pytest -q
# 专用发行包默认地图改为 Town03，避免运行中切换地图。
sed -i -E '/^(ServerDefaultMap|GameDefaultMap)=/ s/Town10HD_Opt/Town03/g' "$CARLA_ROOT/CarlaUE4/Config/DefaultEngine.ini"
# 在独立终端启动，并保持与训练进程相同的 PORT。
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  "$CARLA_ROOT/CarlaUE4.sh" -RenderOffScreen \
  -nosound -quality-level=Epic -graphicsadapter="$ADAPTER" -carla-rpc-port="$PORT"
```

训练终端需单独设置已分配的 CUDA_VISIBLE_DEVICES、PORT 和 PYTHON。各阶段使用独立运行目录。

```bash
ID="$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)-s42"
"$PYTHON" scripts/closed_loop.py probe "$ID-probe" --port "$PORT" &&
"$PYTHON" scripts/closed_loop.py smoke "$ID-smoke" --port "$PORT" &&
"$PYTHON" scripts/closed_loop.py train "$ID-train" --port "$PORT"
```

probe 在同一路段分别全制动和全油门 5 步，核对帧号、RGB、回执及车速分离，再连续执行 24 次不同的控制检测错帧。smoke 在 4 步短回合做一组两轨迹的真实梯度更新，并执行前后验证。正式训练从 A 重新初始化。中断后使用新的运行 ID，向 train 追加 `--resume "$PREV/checkpoints/group-N.pt"`，恢复模型、优化器、历史和随机状态，从下一组重新重置场景。此前的训练记录保留在原运行。

结果位于 `$RTRA_HOME/runs/004-closed-loop/<ID>/`。summary 记录配置、仿真版本和聚合指标。artifacts 保存按步编号的输入图像、终止观测和 decisions.jsonl，包含推理、帧号、原始动作、执行回执和奖励。probe 只保存两次起止图像和速度。
