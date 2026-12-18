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

## 清华首轮结果

正式运行 `20261218T063451Z-1ce2a6a-s42-train`，提交 `1ce2a6a`，种子 42，GPU 4，单张 A100 80 GB 与 CARLA 共用。权重来自 `20261217T230630Z-05116b4-s42-A/checkpoints/batch-100.pt`。使用上面的命令，服务端口 2588，Epic 离屏渲染。发行包安装于 `$RTRA_HOME/cache/carla/0.9.16`。清华由 [CARLA 发布存储](https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.16.tar.gz) 分段获取，整包与本地官方发行包 SHA256 均为 `09e3ebb28df17962f0c997e66f4b914ad5ea6f1d6a6dbbf13c9f87eb38346d57`。

| 运行 ID | 提交 | 检查结果 |
| --- | --- | --- |
| 20261218T062941Z-a65e8eb-s42-probe | a65e8eb | 启动参数未覆盖默认地图，配置检查拦截 Town10HD_Opt。随后动态切图引擎崩溃，改为在独立安装的 DefaultEngine.ini 设置 Town03，重新启动 |
| 20261218T063118Z-a65e8eb-s42-probe | a65e8eb | RGB 与恒定控制检查通过 |
| 20261218T063141Z-a65e8eb-s42-smoke | a65e8eb | 退出码 0，逐帧检查发现 3488 帧之后回执沿用了上一动作，弃用权重 |
| 20261218T063355Z-1ce2a6a-s42-probe | 1ce2a6a | 改用 apply_batch_sync 等待服务端确认后再 tick。初速 3.490 m/s，0.5 秒后全制动 0.385、全油门 4.501 m/s。变更控制检查通过 |
| 20261218T063412Z-1ce2a6a-s42-smoke | 1ce2a6a | 两条四步轨迹完成一次两轮更新，初始两项 KL 和概率比误差均为 0 |
| 20261218T063451Z-1ce2a6a-s42-train | 1ce2a6a | 退出码 0，完整 6 组训练，24 条轨迹 397 步，12 次 AdamW 更新，训练进程峰值分配 28.59 GiB |

前后各 4 个贪心回合，使用两个留出起点，分别有无静止前车。无帧被丢弃。下表的步数包含产生终止事件的一步。回报为回合内奖励直接求和，训练时的折扣只用于优势计算。

| 场景 | 初始 A 回报 | 训练后回报 | 初始步数 | 训练后步数 | 两次终止原因 |
| --- | ---: | ---: | ---: | ---: | --- |
| 12 空车道 | 6.405 | −0.834 | 23 | 17 | 离道 |
| 13 静止前车 | −21.942 | −25.945 | 14 | 15 | 碰撞 |
| 14 空车道 | 6.735 | −1.306 | 23 | 15 | 离道 |
| 15 静止前车 | −21.581 | −24.621 | 14 | 15 | 碰撞 |
| 平均 | **−7.596** | **−13.176** | 18.5 | 15.5 | 两次碰撞，两次离道 |

逐项核对 32 个回合的 decisions.jsonl，共 533 次控制。每次恰好 10 个推理 token，帧号逐次加一，下一车速与后续输入一致，四维动作回执与发出值的最大绝对误差为 0。末轮检查点 `checkpoints/group-6.pt` 中 392 个 LoRA 张量与 4 个动作头张量相对 A 均有变化。末轮权重 SHA256 为 `32033b534f96ba38c6a20043c30ea931497eb4287f2f3f2beba3f07e254ce1ae`。清华保留检查点、日志和逐帧记录。摘要按同一运行 ID 回传，另取回场景 13 的基线首帧和旧探针的全油门末帧用于目检。

**结论**　闭环采样、更新、重置和留出评估已跑通。四个场景回报全部下降，保留 A 作为后续对照。训练中有前车的 12 条轨迹有 10 条碰撞、2 条离道，没有成功停车的轨迹。场景 13 的初始 A 在前车净距约 0.61 米时仍输出 0.53 油门和 0.11 制动。回报中的距离惩罚按每步累计，提前结束还可能减少负奖励，不能仅靠总回报判定避碰能力。下一轮宜先从较低初速、更大车距和能采到成功制动的探索范围开始，单列停车成功率和碰撞时速度。这一轮只覆盖同一地图、两个留出起点、一个随机种子，不支持泛化结论。
