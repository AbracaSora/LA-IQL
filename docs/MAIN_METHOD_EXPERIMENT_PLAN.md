# LA-IQL 主方法与消融实验计划

本计划参考 `acl_laiql.tex` 和当前 `scripts/training/sft.py`，但不把论文或现有代码的参数视为不可修改的约束。目标是在 CUDA 服务器上只跑 Stage 1--3，并用验证集选择效果最好的主方法配置。

## 1. 固定协议

- 数据：`artifacts/g1_formal/splits/` 的 lesson-level split；35/5/10 lessons，train/validation/test 不跨课例。
- 动作空间：31 类交互动作，包含 `END`；最大 rollout horizon=100，step<50 禁止 `END`。
- 随机种子：训练 42；生成 42、43、44。正式报告按 generation-seed 聚合，并报告均值与总体标准差。
- 模型：`Qwen/Qwen3.5-0.8B`；输入最大长度 512；rationale 最大生成长度 256。
- 训练：CUDA 服务器上的 LoRA，physical batch size=4，gradient accumulation=1，有效 batch size=4，gradient clipping=1.0。
- 评测：Distinct-2、Cycle-2、Motif rate、paired bigram JSD、bigram/trigram support、END/合法结构率；同一 test lessons 和 role model 设置必须跨条件复用。

## 2. 主方法 Full LA-IQL

依次运行三个阶段；每阶段 2 epochs，seed=42，后一阶段从前一阶段 `final/` 续训。Stage 4 不纳入本轮主方法实验。

| 阶段 | lr | policy | consistency | LM-action | TD | teacher/self rationale | 结构/恢复权重 |
|---|---:|---:|---:|---:|---:|---:|---|
| Stage 1 | 1e-4 | 0.25 | 0 | 1.0 | 0 | 1.0/0 | action 8, structure 10, rationale-end 50, boundary 30, recovery 0.5 |
| Stage 2 | 1e-4 | 1.0 | 0.1 | 0.5 | 0 | 0.8/0.2 | 5, 8, 30, 20, recovery 0.5 |
| Stage 3 | 5e-5 | 1.0 | 0.1 | 0.5 | 见下方候选 | 0.6/0.4 | 5, 8, 30, 20, recovery 0.75 |

主方法报告使用 Stage 3 checkpoint。Stage 3 的 TD 权重设置为预注册候选集 `{0.05, 0.1, 1.0}`，分别代表当前代码、温和增强和论文文字中的强 TD。三者只用 validation 选择，不得用 test 指标调参；如果第三种设置在验证集上最好，则直接采用第三种，不需要遵循论文或现有代码中的数值。

推理采用 Direct：生成 rationale，policy head 在完整 31-action 空间中取最高 Q/action，再交给 role model 生成 utterance；rationale temperature=0.0，role model 和提示词固定。

## 3. 最小、可解释的消融矩阵

每个条件使用相同 split、seed、epoch、checkpoint 选择和 test rollout。第一轮只做下列四个条件：

1. **Full**：完整四阶段配置。
2. **w/o-TD**：完全复制 Full，只将 Stage 3 的 `td_loss_weight` 从 0.05 改为 0；若保留 Stage 4，则 Stage 4 也应设为 0，避免消融重新引入 TD。
3. **No-rationale policy**：policy head 只接 state 表示，不读取 rationale；LM 仍可训练，但 policy 输入中屏蔽 rationale。用于测试 rationale-conditioned action selection。
4. **No-policy-head / LM-action**：去掉显式 policy-head Q/action 选择，只用 LM action-template 分数选动作。用于测试显式 31 类 policy head 的贡献。

第二轮可加入推理层对照：

- **Direct vs Candidate re-ranking**：同一 Full checkpoint，候选池固定为 6 个 action--utterance proposals；必须同时固定 rationale temperature，否则只能称系统级比较。
- **Frozen BC / LoRA BC**：使用相同 31-action 空间、相同 role model 和 rollout 协议，作为学习基线，不把它们当作 LA-IQL 的单组件消融。

## 4. RQ3/RQ4 配套实验

- RQ3：独立 31-way evaluator，分别使用 state、masked rationale、state+rationale；屏蔽 action symbol、canonical name 和确定性 label 字符串。报告 Macro-F1、accuracy、`Delta_sim = F1(combined)-F1(state)`，并加入 shuffled-rationale 和 majority controls。
- RQ4：对每个 system × generation seed × lesson 保存完整轨迹和抽取结果；报告 UER@100、mean relational degree、late-stage relation growth。不得用单一 composite classroom-quality score 替代三个预注册 endpoint。

## 5. 实验目录和记录

结果写入 `artifacts/baseline_results/` 之外，主方法建议新增：

```text
artifacts/main_method_results/
  full/{config.json, seed_42, seed_43, seed_44, metrics.csv}
  wo_td/{...}
  no_rationale_policy/{...}
  lm_action_only/{...}
```

每个条件必须保存：完整 config、git commit、数据 split manifest/hash、checkpoint 路径、训练日志、生成轨迹、指标和失败样本清单。

## 6. 当前实现与论文设定的风险

1. `pyproject.toml` 的 CUDA 12.8 PyTorch 源应在服务器上确认驱动和 CUDA 版本兼容；以服务器实际可用的 PyTorch wheel 为准。
2. 本轮明确只跑 Stage 1--3，Stage 4 不参与主方法或核心消融比较。
3. TD 权重不再被论文或当前代码固定；候选值必须在实验开始前登记，最终只能由 validation 选择。
4. 论文报告的 Full/no-TD 主要是固定 checkpoint 对比，不能据此声称训练 seed 层面的因果结论；建议主配置和关键消融至少各跑训练 seeds 42/43/44。

## 7. 推荐执行顺序

先运行 data/config preflight，再跑 Stage 1 的短 smoke run；确认结构合法率和 checkpoint 保存正常后，完整跑 Full。随后只改 TD 权重跑 w/o-TD，再做 no-rationale policy 和 LM-action 对照，最后运行 Direct/Candidate reranking 与 RQ3/RQ4 评测。
