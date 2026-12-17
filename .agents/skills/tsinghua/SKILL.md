---
name: tsinghua
description: 在清华服务器 tsinghua 上部署 RTRA-VLA 的指定 Git 提交、管理项目环境、启动或监控实验，并将指定运行的结果同步回本地。适用于本项目的远程操作与排查。
---

# 清华服务器操作规范

从本地通过 `ssh tsinghua` 操作。只查询状态时保持只读。部署、启动、停止和清理分别按用户要求执行。实验入口和参数以对应提交的说明为准，结果格式以 [AGENTS.md 的实验结果与回传](../../../AGENTS.md#实验结果与回传) 为准。

## 项目工作空间

服务器固定使用 `RTRA_HOME=/data/lln/rtra-vla`。项目文件集中在此目录，不改系统 Python、用户全局配置或其他项目。

```text
/data/lln/rtra-vla/
├── repo/                 唯一 Git 工作树，仅存受版本管理的项目代码和文档
├── .venv/                全项目默认共用的 uv 环境
├── datasets/
│   ├── raw/              原始数据，只读使用
│   └── processed/        按版本存放的派生数据
├── models/               预训练模型，供各实验复用
├── runs/                 每次运行独立的结果、日志和检查点
├── cache/                工具与框架缓存
└── tmp/                  可再生成的临时文件
```

本地 worktree 负责开发。服务器不直接改源码，不建额外 worktree、版本快照或跨项目共享目录。切换代码只操作 `repo/`，保留同级资源和历史结果。

## 先检查现场

- 在服务器检查 `df -h /data`、`free -h`、`nvidia-smi`、`tmux ls` 和当前用户的相关进程。结合运行目录、日志和进程工作目录确认是否有任务使用本项目，不能只看 tmux 会话。
- 估算新增数据、下载缓存、预处理临时空间和检查点峰值。空间不足时列出占用与可选处理方案，不自行删文件。GPU 选择以实时占用和分配规则为准。
- 如有任务使用 `repo/` 或 `.venv/`，保持两者不变。同一提交且依赖一致时可以用独立运行目录并行启动。其他版本等相关任务结束后再部署，不中断现有任务。

## 部署一个提交

1. 在本地目标 worktree 用 `git status --short` 和 `git rev-parse HEAD` 核对提交。仅传输已经提交的代码。若所需修改尚未提交，明确指出差异，不把本地未提交内容算入本次部署。
2. 首次部署在服务器创建上述资源目录。仅在 `repo/` 尚不存在时执行 `git init -b server-init /data/lln/rtra-vla/repo`。已有目录先核实 Git 根路径及 `git status --porcelain`，遇到未知文件或本地改动时保留现场，禁止强制覆盖。
3. 在本地从目标分支直接推送到该仓库的同名分支。服务器首次使用占位分支，后续始终以分离 HEAD 运行，避免推送直接改动工作树。若目标提交已在服务器，跳过传输。

   ```sh
   sha=$(git rev-parse --verify HEAD) || exit 1
   branch=$(git symbolic-ref --short HEAD) || exit 1
   git push tsinghua:/data/lln/rtra-vla/repo "$sha:refs/heads/$branch"
   ```

4. 推送失败时核查分支差异，不强推。切换前再次确认仓库干净且无任务依赖当前版本。在服务器 `repo/` 内将 `sha` 设为本地记录的完整提交号，执行 `git switch --detach --no-overwrite-ignore "$sha"`。用 `git rev-parse HEAD` 核对完整 SHA，确认工作树干净。

## 环境与启动

每个远程 shell 和 tmux 任务都要显式加载下列环境。缓存和临时目录在首次部署时创建。

```sh
export RTRA_HOME=/data/lln/rtra-vla
export UV_PROJECT_ENVIRONMENT="$RTRA_HOME/.venv"
export UV_CACHE_DIR="$RTRA_HOME/cache/uv"
export UV_PYTHON_INSTALL_DIR="$RTRA_HOME/cache/uv-python"
export XDG_CACHE_HOME="$RTRA_HOME/cache"
export HF_HOME="$RTRA_HOME/cache/huggingface"
export TORCH_HOME="$RTRA_HOME/cache/torch"
export TMPDIR="$RTRA_HOME/tmp"
cd "$RTRA_HOME/repo" || exit 1
```

- 当项目已有 `pyproject.toml` 和 `uv.lock` 时，在环境空闲时执行 `uv sync --locked`。缺少依赖声明或锁文件时报告实际情况，在本地解决依赖并提交。不要在服务器临时改锁文件或向系统环境补包。
- 运行时使用 `$RTRA_HOME/.venv/bin/python`，核对解释器和实际导入的源码路径。记录 Python、框架、CUDA、锁文件版本和 GPU。已满足依赖的并行任务直接复用环境，不触发自动同步。
- 在 `$RTRA_HOME/runs/<编号>-<主题>/<运行ID>/` 创建独占目录，末级用 `mkdir` 检测冲突。配置输出、日志和检查点路径，显式指定获分配的 `CUDA_VISIBLE_DEVICES`。先用单独的运行 ID 做小样本验证。
- 允许直接运行时，长任务使用独立的 `tmux` 会话，命名为 `rtra-<实验编号>-<运行ID>`。在会话内记录实际启动命令、进程号、日志和退出码。确认进程、GPU、首批计算及输出路径均符合预期。
- 监控时核对最新日志时间、进度、指标和检查点。汇报运行 ID、提交、设备、进度、异常及日志路径。停止任务时只处理指定运行，确认进程退出并检查资源释放。

## 归档与回传

先检查退出码和预期产物。按 AGENTS.md 归档成功、失败或中断的运行，确认脱敏且不再写入后，在远端 `summary/` 内执行 `find . -type f ! -path ./SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS`。检查命令成功且清单非空。

从本地仓库根目录拉取。将 `topic`、`run_id` 设为已核实的单个目录名，拒绝空值、斜杠和路径跳转。以下命令只传输和校验摘要。

```sh
set -eu
for part in "${topic:?}" "${run_id:?}"; do
    case "$part" in .|..|*/*) exit 1 ;; esac
done
rel="runs/${topic:?}/${run_id:?}"
dest="${RTRA_HOME:-$(cd .. && pwd)/rtra-vla-artifacts}/$rel"
mkdir -p "$dest/summary.partial"
rsync -rt --partial --checksum "tsinghua:/data/lln/rtra-vla/$rel/summary/" "$dest/summary.partial/"
(cd "$dest/summary.partial" && sha256sum -c SHA256SUMS)
```

核对清单覆盖的文件、`run.json` 的运行 ID、提交和终态。全部通过且目标不存在时才把 `summary.partial/` 重命名为 `summary/`。已有摘要按 AGENTS.md 处理冲突。按需单独回传大文件，禁止 `--delete`。分别报告远端任务状态、本地验收路径和仍在远端的文件。清理需要用户确认范围并先核实文件已无任务依赖。
