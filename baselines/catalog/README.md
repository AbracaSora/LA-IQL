# Baseline 分类归档

本目录是项目 baseline 的逻辑归档层。可执行脚本、轨迹和 checkpoint 保留原路径，避免破坏已经冻结在协议、结果 JSON 和审计文件中的引用。

- 机器可读注册表：`baseline_catalog.json`
- 一致性检查：`python baselines/audit_baseline_catalog.py`
- 轨迹目录说明：`traj_baselines/README.md`

## 分类

| 类别 | 系统 | 论文定位 |
|---|---|---|
| 诊断性统计 | `uniform_random`、`expert_frequency`、`markov_1` | 检验指标和数据结构，不代表领域先进方法 |
| 同任务学习 | `sft_bc`、`lora_policy`、`lm_likelihood_rerank`、`sft_rationale` | 与 LA-IQL 使用相同任务和数据的核心学习对照 |
| 通用 LLM | `direct_role_llm`、`role_multi_agent` | 无本地策略训练的通用模型对照 |
| 教育领域 | `constrained_teacher_prompt`、`educhat_*` | 补足与教育对话研究的直接联系 |
| 外部离线 RL | `scope_rl_discrete_cql` | 外部算法适配；当前受 reward 定义阻塞 |
| 描述性参照 | `heldout_expert_reference` | 只提供专家参考，不进入显著性比较 |
| 目标系统/消融 | `la_iql_stage3_3`、`la_iql_direct_generation` | 不计入 baseline 数量，单独报告 |

## 生命周期规则

1. `formal_complete` 只用于满足当前正式协议的系统。
2. `short_complete` 不能支持整课或长程结论。
3. `partial`、`implemented` 和 `blocked` 不得混入已完成结果表。
4. G3 还要求每个非 `END` turn 同时有 `state`、非空 `rationale` 和 `selected_action`；注册表中的 `g3_eligible` 只是方法级预期，最终以 `scripts/evaluation/evaluate_g3.py` 的逐 run 审计为准。
5. 新 baseline 必须先登记类别、目标、实现入口、输出根目录和状态，再进入正式协议。

## 脚本职责归档

| 职责 | 文件 |
|---|---|
| 统计 baseline | `statistical_baselines.py` |
| 本地/API baseline 训练与 rollout | `g1_baselines.py` |
| EduChat | `download_educhat.py`、`educhat_baseline.py` |
| 外部离线 RL | `scope_rl_discrete_cql.py` |
| 数据切分 | `create_formal_split.py` |
| 正式运行编排 | `run_*.py`、`run_*.ps1` |
| 评测与汇总 | `evaluate_*.py`、`finalize_*.py`、`render_*.py` |
| 交付审计 | `audit_*.py` |
