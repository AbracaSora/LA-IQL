# SFT-Rationale (capacity- and budget-matched)

`sft_rationale` 是 G3 的同任务纯监督强基线。它回答的问题是：在容量、数据暴露和优化预算可比时，完整 LA-IQL 是否优于只学习人工 rationale 与动作标注的监督系统。

它不是 `w/o TD loss` 消融。一次严格的 `w/o TD` 消融应只关闭 TD、保留 consistency、自生成 rationale conditioning、wrong-prefix recovery 等其余 LA-IQL 机制；本基线把这些方法特有机制全部关闭，因此估计的是“完整方法体系相对纯监督体系”的总体增益，不能归因给 TD 单个组件。

## 冻结契约

机器可读契约位于 `baselines/contracts/sft_rationale_capacity_budget_v1.json`。训练 manifest 会记录该文件的 SHA-256；契约变化后，旧 checkpoint 不会被当作同一实验继续使用。

保留的训练信号：

- teacher-forced rationale language-model loss；
- canonical action-template MLE；
- 31-way supervised action cross-entropy。

关闭的机制：

- inverse-Q TD / IQ-Learn；
- 显式 LM-policy consistency；
- self-generated rationale policy conditioning；
- wrong-prefix recovery；
- Q-value 解释或 Q-value reranking。

匹配项包括 `RationaleDualHeadLLM`、Qwen3.5-0.8B、LoRA 配置、31 动作空间、训练样本、三阶段共 6 epoch、effective batch size、计划 optimizer steps、学习率、最大长度和 token/action 权重。受 8 GiB 显存限制，三个 stage 均使用物理 batch 1、梯度累积 4，因此有效 batch 保持为 4。LA-IQL 与本基线必须采用相同设置。这里的 budget-matched 指相同的数据暴露与优化步预算；关闭额外损失分支后，不主张逐步 FLOPs 或 wall-clock 完全相同。

## 数据与模型选择

冻结单元是 lesson：35 个 train lessons、5 个 validation lessons、10 个 test lessons，三者必须互斥。训练只读取 `artifacts/g1_formal/splits/train/data`；每个 stage 都使用固定的 `validation/data`，不再从训练样本随机切分。test 只用于最终 rollout 和评测，不能用于 checkpoint 选择、阈值调整或失败后的契约修改。

当前 checkpoint 门是每阶段固定验证集上的自由生成格式合法率至少 95%。这是实现完整性门，不是从 test 调出来的效果阈值。

## 训练前检查

正式训练前逐 seed 运行：

```powershell
.venv\Scripts\python.exe -m baselines.sft_rationale_baseline preflight --seed 42 --device cuda --local-only --require-cuda --check-model
```

preflight 会失败关闭地检查：静态契约与代码、35/5/10 lesson 集合及 manifest、train/validation/test 泄漏、样本可用数和动作覆盖、逐阶段容量/预算字段、禁用损失、模型配置与 tokenizer 本地缓存、CUDA，以及输出目录是否可安全写入。报告写入 `artifacts/sft_rationale_preflight/preflight_seed42.json`。

只查看冻结配置而不检查硬件或加载模型：

```powershell
.venv\Scripts\python.exe -m baselines.sft_rationale_baseline show-config --seed 42 --local-only
```

## 训练与后续评测

preflight 通过后运行单个 seed：

```powershell
.venv\Scripts\python.exe -m baselines.sft_rationale_baseline train --seed 42 --stage all --device cuda --local-only
```

训练命令会再次自动执行完整 preflight。阶段 checkpoint 写入 `checkpoints/baselines/formal/sft_rationale_seed42/stage{1,2,3}/final`，并保存运行契约、数据哈希、逐阶段配置和计划 optimizer steps。程序不会覆盖不符合当前契约的非空输出目录。

三种子完整流水线：

```powershell
powershell -File baselines/run_sft_rationale_formal_100.ps1
```

该脚本按 seed 42、43、44 执行 preflight、训练、formal_100 rollout 和审计。正式轨迹固定使用 10 个 held-out lessons、最多 100 步、最早第 50 步 END、每角色 3 个候选；选择分数明确记录为 `supervised_policy_logit`，不能解释为 Q value。

三种子全部通过审计后再运行：

```powershell
powershell -File baselines/evaluate_sft_rationale_g1_g2.ps1
powershell -File baselines/evaluate_sft_rationale_g3.ps1
```

这两个评测入口会先验证 matched LA-IQL comparator marker，并只接受 `traj_rd/formal_100_matched/la_iql/seed{42,43,44}`。现有 `checkpoints/sft_stage3_3` 使用 `data`、样本级随机验证，而且 stage 3 虽然物理 batch 为 2，却没有两步梯度累积、有效 batch 仍为 2，不能作为本基线的 capacity/budget-matched 对照；必须另行按同一冻结契约重训 LA-IQL。该限制不阻塞 SFT-Rationale 自身训练，但在 matched LA-IQL 完成前会阻止成对 G1/G2/G3 比较。

在正式 checkpoint 和轨迹生成前，catalog 状态只能是 `implemented`，不能写成已完成实验结果。
