# Baseline 实验代码

## 可复用入口

- `g1_baselines.py`：行为克隆（BC）和直接 role-conditioned LLM baseline。
- `statistical_baselines.py`：离散动作的统计策略 baseline。
- `educhat_baseline.py`：EduChat 推理 baseline；`download_educhat.py` 负责下载 checkpoint。
- `scope_rl_discrete_cql.py`：Discrete CQL 离线强化学习 baseline。
- `sft_rationale_baseline.py`：匹配设置的 SFT rationale baseline。
- `laiql_frozen_rerank.py`：固定候选池上的 LA-IQL reranking 对比。

## 已归档

`archive/` 保存面向当前论文实验批次的一次性脚本，包括正式 split 创建、`@100` 批量运行/收尾、结果渲染和审计。需要复现实验时优先使用上面的入口；只有复核历史交付物时才使用归档脚本。
