# DUA｜固定推理 token 预算下的持续推理驾驶模型

**Drive While Thinking · 模型原理与架构 v0.2 · 四维动作 · 同步仿真版**\
2026-12-16 · 闭环仿真研究草案

**首版数据接口**　Bench2Drive 每帧配一条 $K=10$ 的决策标签。处理完第 10 个 token 后，动作头一次输出 **[steer, throttle, brake, reverse]**。前三维为连续值，第四维为二值倒挡请求。四个值共同表示一个动作，回写占一个位置。

**核心问题**　每生成并处理完固定的 $K$ 个推理 token 就输出一个动作，模型能否在给出当前动作的同时，利用后续周期继续解决同一个驾驶问题？

**同步规则**　每轮只接收一次当前观测，仿真环境在模型推理期间暂停。模型处理完 $K$ 个推理 token 后提交一个四维动作，环境据此推进固定仿真步长 $\Delta t$，返回下一轮观测。改变 $K$ 只改变每个动作前的推理量，不改变仿真步长。

**本版设计**　共享 VLM 主干接两个输出头。语言头逐步生成推理 token，主干处理完第 $K$ 个后，小型 MLP 从当前隐状态解码四维动作。每个控制周期只提交一次动作。实际执行值经过独立的 Action Embedding 投影，作为一个新的输入位置拼回序列。动作无需分词，也无需等待模型生成结束标记。

## 一、模型原理

### 1. 一个驾驶问题可以跨越多个动作

设想仿真车辆正在接近一处有遮挡的交叉口。模型需要持续判断一辆横向来车是否会与自车的预计路径冲突。判断尚有不确定性时，当前周期依然需要输出动作。

| 控制周期 | 新观测 | 可跨帧延续的计算 | 本周期输出 |
|---|---|---|---|
| $t$ | 横向车辆短暂出现 | 建立候选运动方向，记录尚不确定的量 | $A_t$ |
| $t+1$ | 车辆被遮挡 | 根据上一帧估计与自车实际运动，更新可能位置 | $A_{t+1}$ |
| $t+2$ | 车辆再次出现 | 用新证据排除不成立的预测，修正当前判断 | $A_{t+2}$ |

表中描述的是希望模型具备的能力。仅能记住车辆曾经出现，说明历史信息有用。要证明模型在持续计算，还需验证它是否使用并修正了之前未完成的判断。

本阶段只研究局部驾驶决策。场景限定为局部目标明确的短片段，例如沿当前车道通过交叉口。若同一观测同时允许左转、右转和直行，且没有局部指令，就无法唯一确定期望动作。这类片段先排除，或按局部驾驶指令单独分组。模型不接收目的地、全局路线或长期任务进度，也不接入外部记忆管理器。

### 2. 观测与动作一一对齐

设 $s_t$ 为第 $t$ 轮开始时的完整仿真状态，$\tau_t$ 为仿真时间。模型只接收该时刻可见的图像 $I_t$ 和自车状态 $x_t^{\rm ego}$，不直接读取仿真真值或再次堆叠历史帧。时间戳用于对齐。

$$
\begin{aligned}
O_t &= \Omega(s_t)=(I_t,x_t^{\rm ego},\tau_t),\\
a_t^{\rm cmd} &= f_\phi(h_{t,K}),\\
s_{t+1} &= F_{\Delta t}(s_t,a_t^{\rm exec}),\\
\tau_{t+1} &= \tau_t+\Delta t,\qquad O_{t+1}=\Omega(s_{t+1}).
\end{aligned}
$$

在输入序列中，$A_t$ 表示由 $O_t$ 引出的实际执行动作，$O_{t+1}$ 是执行后的结果。每轮有一个完整块 $[O_t,C_t,A_t]$。下一帧只作为下一块的开头出现一次。

$$
[O_1,\underbrace{c_{1,1},\ldots,c_{1,K}}_{C_1},A_1,\;
 O_2,\underbrace{c_{2,1},\ldots,c_{2,K}}_{C_2},A_2,\ldots]
$$

按仿真时间统计，每个非终止决策点都对应一次动作输出。

$$
f_{\rm obs}=f_{\rm act}=\frac{1}{\Delta t},\qquad
r_{\rm reason}=\frac{K}{\Delta t}.
$$

$r_{\rm reason}$ 是每仿真秒对应的推理 token 数。环境可以等待模型完成计算，因此此阶段的结果不能证明真实硬件上的实时性。

#### 每轮固定 K 步

用 $t$ 表示控制周期，$j$ 表示本轮已经送回主干并处理完的推理 token 数。每次实验预先指定一个整数 $K$，所有周期都使用同一个值。$K$ 是确切步数。只有当 $j=K$ 时才调用动作头。

$$
\boxed{
a_t^{\rm cmd}=f_\phi(h_{t,K}),\quad
e_t^A=E_\psi(a_t^{\rm exec}),\quad
C_t=(c_{t,1},\ldots,c_{t,K})
}
$$

| 符号 | 形状或取值 | 含义 |
|---|---|---|
| $O_t$ | 图像、自车状态、采样时间 | 周期开始时由仿真环境提供 |
| $C_t$ | $K$ 个离散 token | 本轮新增的推理片段，可在语义未结束时暂停 |
| $h_{t,j}$ | $\mathbb R^D$ | 处理完本轮观测和前 $j$ 个推理 token 后，最后一个位置的末层隐状态 |
| $a_t^{\rm cmd},a_t^{\rm exec}$ | $[-1,1]\times[0,1]^2\times\{0,1\}$ | 提交的指令和仿真器确认的执行动作，使用同一种动作定义 |
| $e_t^A$ | $\mathbb R^D$ | 实际执行动作占用的一个连续 embedding 位置 |
| $W_t$ | 至多 $N$ 个已完成周期 | 当前周期开始时可见的短期历史 |

**首版预算为 10 时的时序**如下。生成一个 token 后，还要把它送入主干，下一隐状态才能包含它。

| 已处理的前缀 | 可读状态 | 可用操作 |
|---|---|---|
| $W_t,O_t$ | $h_{t,0}$ | 生成 $c_{t,1}$ |
| 再处理 $c_{t,1}$ | $h_{t,1}$ | 生成 $c_{t,2}$ |
| 再逐个处理 $c_{t,2}$ 至 $c_{t,9}$ | $h_{t,2}$ 至 $h_{t,9}$ | 依次生成下一 token，直到 $c_{t,10}$ |
| 再处理 $c_{t,10}$ | $h_{t,10}$ | 读出并提交 $\hat a_{t,10}$，不生成第 11 个 token |

每轮只调用一次动作头，提交一次动作。计数器在接收下一轮观测时归零，历史窗口继续保留。

## 二、模型架构

### 3. 共享主干与双输出头

原型暂选 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)，保留原生视觉编码器、多模态投影、因果解码器和语言头。新增两个独立的小型 MLP，分别负责动作解码和动作回写。下文 $D$ 取自实际主干配置。模型规模、隐藏层宽度和时延均未做实测。

#### 图 1　单轮内如何生成 K 个 token 并读出动作

~~~mermaid
flowchart TB
    W["历史窗口 Wₜ"] --> P["共享 VLM · Prefill 一次"]
    X["当前观测编码 Xₜ"] --> P
    P -->|"j = 0"| H["当前隐状态 hₜ,ⱼ 与 KV 缓存"]
    H --> R{"j = K？"}
    R -->|"否，取当前隐状态"| L["语言头生成第 j+1 个 token"]
    L --> E["文本嵌入 E_L"]
    E --> D["共享 VLM · 增量处理一个 token"]
    H -->|"沿用 KV 缓存"| D
    D -->|"更新隐状态与缓存，j 加 1"| H
    R -->|"是，取最终隐状态"| A["动作 MLP · D → 256 → 4"]
    A --> Y["四维指令（转向、油门、制动、倒挡）"]
~~~

Prefill 和增量解码共用同一个 VLM。历史与当前观测在本轮开始时输入一次。循环内每次只追加一个新 token 的嵌入，并保留该 token 作为本轮片段的一部分。计数器在主干处理完这个 token 后才加一。若 $K=0$，直接从预填充得到的隐状态读出动作。

#### 图 2　仿真推进与下一轮输入

~~~mermaid
flowchart TB
    Y["四维指令（转向、油门、制动、倒挡）"] --> S["仿真器执行并推进一步 Δt"]
    S -->|"实际执行值"| E["动作嵌入 · 4 → 256 → D"]
    X["本轮观测编码 Xₜ"] --> B["按观测、推理、动作顺序拼成 Bₜ"]
    C["本轮 K 个推理 token 的嵌入"] --> B
    E --> B
    W["旧窗口 Wₜ"] --> U["追加完整块，按周期截断"]
    B --> U
    U --> N["新窗口 Wₜ₊₁"]
    S -->|"下一帧"| O["下一观测编码 Xₜ₊₁"]
    N --> P["下一轮 Prefill"]
    O --> P
~~~

图 2 中的本轮观测和推理片段均来自图 1，不重复采样或生成。实际执行值补齐当前块，下一帧只进入下一轮。仿真器在整个过程中仅推进一次。若仿真终止，则不再启动下一轮。

### 4. 自回归输入和因果信息流

观测块 $X_t=E_O(O_t)\in\mathbb R^{n_t\times D}$ 包含当前前视图像与同步车速。加速度和横摆角速度可在来源与时序核实后加入。当前帧的专家控制量不得混入观测。图像沿用原生视觉编码，标量暂用长度受限的文本字段。令 $E_L$ 为原语言词嵌入表，以 $\Vert$ 表示沿序列维拼接。

$$
\begin{aligned}
Z_{t,j}&=W_t\Vert X_t\Vert E_L(c_{t,1:j}),\\
h_{t,j}&=\operatorname{Last}\!\left(B_\theta(Z_{t,j})\right),\\
p(c_{t,j+1}\mid Z_{t,j})&=\operatorname{softmax}(W_Lh_{t,j}+b_L+M),\quad j<K.
\end{aligned}
$$

其中 $M$ 为词表掩码，允许生成的推理 token 对应 0，其他位置为 $-\infty$。当 $j=0$ 时，推理前缀为空。语言头连续生成 $K$ 个推理 token，动作头只读取 $h_{t,K}$。视觉输入与实际动作由外部追加，文本生成和动作决策共享因果上下文。当前动作的回写位置严格晚于动作读出位置，避免提前看到答案。

### 5. 四维动作解码（Action Head）

动作维度 $d_a=4$。离线监督来自[数据管线方案 C](DUA_Bench2Drive_Data_Pipeline_v0.1.md#3-对齐图像与动作)，由同帧 `expert_assessment` 索引解码得到。动作头回归三个连续值并预测倒挡请求的二分类 logit，采用 [CARLA VehicleControl](https://carla.readthedocs.io/en/0.9.15/python_api/#carlavehiclecontrol) 的控制范围。所有向量统一按下表排序，传给仿真器时使用参数名，避免构造函数的顺序与本项目不同。

| 索引 | 字段 | 有效范围 | 用途 |
|---|---|---|---|
| 0 | steer | $[-1,1]$ | 归一化转向控制量，无角度单位 |
| 1 | throttle | $[0,1]$ | 油门控制量 |
| 2 | brake | $[0,1]$ | 制动控制量 |
| 3 | reverse | 0 或 1 | 是否请求倒挡，与车辆实际运动方向分别记录 |

设 $m$ 为各通道中心，$s$ 为半量程，主干宽度为 $D$，动作头中间宽度初设 $r=256$。

$$
m=(0,0.5,0.5,0.5)^\top,\qquad s=(1,0.5,0.5,0.5)^\top.
$$

$$
\begin{aligned}
u_t&=\operatorname{SiLU}(W_1h_{t,K}+b_1),\\
z_t&=W_2u_t+b_2,\\
y_{t,1:3}&=\tanh(z_{t,1:3}),\qquad p_t=\sigma(z_{t,4}),\\
\hat a_{t,K}&=\left(y_{t,1},\frac{1+y_{t,2}}{2},\frac{1+y_{t,3}}{2},\mathbf{1}[p_t\ge\tau]\right)^\top .
\end{aligned}
$$

公式中的分量从 1 开始编号，数据数组从 0 开始。$W_1\in\mathbb R^{256\times D}$，$W_2\in\mathbb R^{4\times256}$。若批量大小为 $B$，每轮读出形状为 $[B,4]$。前三维做连续回归，第四维用原始 logit 和专家二值标签计算二分类损失，仅在推理时应用阈值 $\tau$。阈值与损失权重留待验证。四维接口保留 TCP 表的全部控制字段，不包含手刹或手动挡位编号。

### 6. 四维动作回写（Action Embedding）

模型提交 $a_t^{\rm cmd}$ 后，仿真器可能对动作进行限幅或修改。回写采用仿真器确认的控制输入 $a_t^{\rm exec}$。车速等物理响应随下一帧观测进入，不能与执行指令混用。

$$
\begin{aligned}
y_t^{\rm exec}&=(a_t^{\rm exec}-m)\oslash s,\\
v_t&=\operatorname{SiLU}(U_1y_t^{\rm exec}+d_1),\\
\boxed{e_t^A}&=e_{\rm ACT}+U_2v_t+d_2.
\end{aligned}
$$

$\oslash$ 表示逐维除法。$U_1\in\mathbb R^{r_e\times 4}$，$U_2\in\mathbb R^{D\times r_e}$，原型暂取 $r_e=256$。$e_{\rm ACT}$ 是可学习的动作类型向量，直接加在投影结果上，不额外占据序列位置。初始化时检查输出向量范数与原词嵌入的量级。

离线训练时，使用解码后的专家指令 $a_t^*$ 作为监督，并在读出后将同一指令按上述公式归一化为 $(\mathrm{steer},2\,\mathrm{throttle}-1,2\,\mathrm{brake}-1,2\,\mathrm{reverse}-1)$ 再回写。在线仿真时改用确认的执行值。原始文件保存原量程，避免重复归一化。

两个 MLP 不共享权重，也无需满足 $E_\psi(f_\phi(h))=h$。回写只表达执行了什么动作，原有观测与推理仍保留在短期窗口内。

$$
\begin{aligned}
B_t&=X_t\Vert E_L(C_t)\Vert [e_t^A],\\
Z_{t+1,0}&=\operatorname{Window}(W_t\Vert B_t)\Vert X_{t+1}.
\end{aligned}
$$

当执行回执随下一帧返回时，先补齐上一周期动作，再接入新观测。若只能取得指令值，应显式标明其来源。回写 embedding 可以和下一观测一起 prefill，无需单独再生成一个动作 token。

## 三、运行机制

### 7. 推理 token 的计数规则

每轮先处理观测，再重复 $K$ 次“生成一个推理 token 并将它送回主干”，最后解码一个四维动作。观测、历史缓存、格式标记和动作 embedding 均不计入 $K$。计数期间屏蔽 EOS 和其他结束标记，不因句子结束而提前输出动作。推理片段也可以在句子中间结束。

$$
|C_t|=K,\qquad
N_{\rm reason}(T)=TK,\qquad N_{\rm action}(T)=T.
$$

$T$ 表示已完成的控制周期数。例如 $K=10$ 时，三轮累计生成 30 个推理 token，分别在第 10、20、30 个推理 token 处理完成后输出动作。$K=0$ 单独作为无推理对照，直接从 $h_{t,0}$ 读出动作。

### 8. 固定窗口

对完整周期块做截断。令 $L$ 为总位置预算，$P$ 为固定前缀长度，$R=n_{\max}+K+1$ 为当前周期预留空间。要求 $P+R\le L$。

$$
\begin{aligned}
\ell_i&=n_i+K+1,\\
m_t&=\max\left\{q\in\{0,\ldots,\min(N,t-1)\}:
P+\sum_{i=t-q}^{t-1}\ell_i+R\le L\right\},\\
W_t&=[\mathrm{Prefix}, B_{t-m_t},\ldots,B_{t-1}].
\end{aligned}
$$

若 $m_t=0$，历史仅含固定前缀。每轮增加的一个动作位置来自连续向量。以观测占 256 个位置、推理 10 步为例，过去 20 轮共占 $20(256+10+1)=5340$ 个位置。

先用整窗重算建立参考实现，再优化 KV Cache。删除旧 KV 后，剩余状态仍可能包含被移除前缀的信息，结果与重算可能不同。应单独核对位置编码、图像边界和缓存淘汰后的输出偏差。窗口外没有长期记忆。

### 9. 单周期伪代码

~~~python
def control_step(simulator, obs, history, K, dt, reverse_threshold):
    # obs 为 O_t。仿真器只在 step 时推进。
    window = recent_complete_blocks(history, reserve=current_block_cap)
    h, cache = prefill(window, encode_observation(obs))  # h[t, 0]
    fragment = []

    for _ in range(K):
        token = choose_reasoning_token(lm_head(h), mask_end_tokens=True)
        fragment.append(token)
        h, cache = decode_one(token, cache)  # token 已进入 h

    center = vector(0.0, 0.5, 0.5, 0.5)
    half_range = vector(1.0, 0.5, 0.5, 0.5)
    z = action_mlp(h)  # D -> 256 -> 4
    steer, throttle, brake = center[:3] + half_range[:3] * tanh(z[:3])
    reverse = sigmoid(z[3]) >= reverse_threshold
    next_obs, executed, done = simulator.step(
        steer=steer, throttle=throttle, brake=brake, reverse=reverse, dt=dt)
    executed = vector(executed.steer, executed.throttle, executed.brake,
                      float(executed.reverse))
    y_exec = (executed - center) / half_range
    e_action = action_type + action_projector(y_exec)
    history.append_block(obs, fragment, e_action)
    return next_obs, done


K = 10
obs = simulator.reset()
history.clear()
done = False
while not done:
    obs, done = control_step(simulator, obs, history, K, dt, reverse_threshold)
~~~

伪代码采用同步仿真接口。每轮仅调用一次 step，历史写入本轮输入观测、推理片段与实际执行值。返回的 next_obs 留给下一轮使用。若场景终止，末帧仅用于评估，不再对它生成动作。新场景开始前清空历史与缓存。

## 四、这版模型要验证什么

**最关键的对照是保留相同的观测和动作历史，只改变过去的推理片段是否可见。** 这样才能区分跨帧推理的贡献和多帧观测本身的收益。

| 对照 | 本轮可读历史 | 要回答的问题 |
|---|---|---|
| 直接动作 | 过去的观测和动作，当前 $K=0$ | 增加推理 token 能否改善决策？ |
| 每帧独立推理 | 过去的观测和动作，当前生成 $K$ 步 | 只靠本轮推理能做到什么？ |
| 持续推理 | 同样的观测和动作，另外保留历史推理片段 | 跨帧延续是否提高闭环表现？ |
| 预算扫描 | 每次实验固定一个 $K$，如 1、2、4、8、10 | 每个动作前多生成几个推理 token 是否改善结果？ |

扫描 $K$ 时固定仿真步长、初始场景和观测采样方式。闭环中不同动作会导致后续观测分化，若需完全相同的历史，应另做离线回放。比较持续推理与独立推理时，固定 $K$、可见观测范围和仿真步长。确保两组能看到相同轮数的历史，避免额外文本挤掉早期图像。即使持续推理优于独立推理，也只能先说明历史推理有用。要验证计算能否跨帧累积，还需控制新增证据与提前行动机会。

**留给训练讨论的三个问题**

1. 如何获得能在新观测到来后自然接续、也能推翻旧判断的短推理片段？
2. 如何让同一模型在不同的固定 $K$ 设置下都能预测合理动作？
3. 如何区分真正利用历史推理与简单重复上一帧动作？

## 技术参考

- [Qwen3-VL-2B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 与 [Transformers 接口](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)用于核对主干、输出隐状态和多模态输入。四维动作头、动作嵌入和控制调度需要自行实现。
- [G0.5](https://arxiv.org/abs/2608.11739) 提供统一推理与动作 token 的机器人先例。本版采用四维动作头和连续回写，不扩展离散动作词表。
- [StreamingVLM](https://arxiv.org/abs/2510.09608) 讨论视觉流的有界缓存。首版先使用统一的完整周期窗口。
