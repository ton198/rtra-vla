# 数据源和配置

本目录只保存可复现的来源清单和共享默认值。原始压缩包和生成的标注保存在工作树外的 `RTRA_HOME`。

- `mini.json` 是 [Bench2Drive 0.0.4 Mini 清单](https://raw.githubusercontent.com/Thinklab-SJTU/Bench2Drive/0.0.4/docs/bench2drive_mini_10.json) 的原始副本。
- `base.json` 是[同版本 Base 清单](https://raw.githubusercontent.com/Thinklab-SJTU/Bench2Drive/0.0.4/docs/bench2drive_base_1000.json)的原始副本。
- `data_pipeline.toml` 控制采样率、单次提交帧数和重写上限。每次提交的帧数与一次下载的片段数相互独立。

`src/rtra_vla/data/sources.py` 固定清单 SHA256 和下载版本，核对 Mini 子集，按场景及压缩包哈希排序后轮流分配批次。每批内部按压缩包字节数升序排列。若清单或分配规则改变，应单独记录版本，避免拿历史批号表示新的片段组合。

`src/rtra_vla/data/tokenization.py` 固定 Student 词表和决策 token 预算。根目录的 `uv.lock` 由 uv 根据 `pyproject.toml` 生成，记录 CPU 管线依赖版本。
