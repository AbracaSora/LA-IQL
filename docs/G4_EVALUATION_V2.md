# G4 v2：固定语境课堂适切性评测

## 1. 评测问题

G4 v2 检验：在完全相同的课堂状态下，LA-IQL 选择并实现的发言是否比强基线更适切。

唯一主端点是 `overall classroom appropriateness`（1--5）。七个次级维度用于解释差异：

- action realization；
- contextual relevance；
- role consistency；
- pedagogical appropriateness；
- factuality and safety；
- non-redundancy；
- substantive contribution。

主分析允许两个系统在同一 state 下选择不同动作，衡量端到端课堂发言质量；脚本同时自动报告 `same_selected_action=true` 子集，用于较弱但更纯粹的语言实现诊断。严格的 realization-only 实验仍应在生成阶段给各系统强制输入同一 action。

自动重复、schema 泄漏和显式角色冲突只作审计。LLM-as-Judge 可以用于 pilot、筛查和补充证据；在与至少一批双人盲审结果完成校准前，不作为论文主证据。

实现入口是 `scripts/evaluation/evaluate_g4_v2.py`。该脚本不调用或继承旧 `testG4` 的逻辑。

## 2. 为什么必须匹配 state

各系统的自由 rollout 会把自己生成的 utterance 写回历史，因此第二轮之后上下文通常已经分叉。把这些记录直接配对，会同时测量此前策略路径和当前话语质量，无法回答 G4。

新版使用以下严格配对键：

```text
generation_seed + lesson_id + SHA256(canonical state JSON)
```

只有 state 指纹完全一致的回答才能形成 pair。没有交集时命令硬失败。正式实验应从 held-out lessons 冻结一批共同 states，让所有系统分别在这些 states 上生成回答。自由 rollout 仍用于 G1/G2，不应代替 G4 fixed-context 数据。

## 3. 准备盲评材料

下面的命令使用现有 `formal_100` 三种子轨迹做 preflight：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluation.evaluate_g4_v2 prepare `
  --target-system la_iql `
  --baseline-system direct_role_llm `
  --baseline-system constrained_teacher_prompt `
  --source la_iql@42=traj_rd\formal_100\la_iql\seed42 `
  --source la_iql@43=traj_rd\formal_100\la_iql\seed43 `
  --source la_iql@44=traj_rd\formal_100\la_iql\seed44 `
  --source direct_role_llm@42=traj_baselines\formal_100\direct_role_llm\seed42 `
  --source direct_role_llm@43=traj_baselines\formal_100\direct_role_llm\seed43 `
  --source direct_role_llm@44=traj_baselines\formal_100\direct_role_llm\seed44 `
  --source constrained_teacher_prompt@42=traj_baselines\formal_100\constrained_teacher_prompt\seed42 `
  --source constrained_teacher_prompt@43=traj_baselines\formal_100\constrained_teacher_prompt\seed43 `
  --source constrained_teacher_prompt@44=traj_baselines\formal_100\constrained_teacher_prompt\seed44 `
  --min-shared-states 1 `
  --output-dir artifacts\g4_v2_preflight
```

当前仓库实测可得到 60 个 pair：LA-IQL 对两个 baseline 各 30 个，即 10 lessons × 3 seeds × 每条 rollout 的共同初始 state。这只适合作为流程 pilot；正式 G4 应使用更多预先冻结的共同 states，并把 `--min-shared-states` 提高到预注册数量。

主要产物：

```text
source_audit.csv             输入完整性审计
blinded_responses.jsonl      不含系统身份的单条人评材料
blinded_pairs.jsonl          LLM A/B 评审输入索引
response_manifest.csv        解盲映射，只在分析阶段使用
pair_manifest.csv            配对和统计单元
automatic_diagnostics.csv    确定性审计指标
human_ratings_template.csv   人工评分模板
rubric.json                  冻结 rubric
evaluation_config.json       数据 hash、commit、抽样与配对契约
```

`blinded_responses.jsonl` 可单条呈现给人工评审，避免并排输出泄漏系统风格。每条建议至少两名独立评审，至少 20% 三重标注。

## 4. LLM-as-Judge

默认使用 OpenAI-compatible Chat Completions。评审输入不含系统名；每个 pair 默认评审三次，相邻 repetition 强制交换 A/B 位置。成功结果逐条追加写入，命令中断后可安全续跑。

```powershell
$env:OPENAI_API_KEY='...'  # 不写入配置或产物
$env:OPENAI_BASE_URL='https://your-compatible-endpoint/v1'  # 官方 OpenAI 可省略

.\.venv\Scripts\python.exe -m scripts.evaluation.evaluate_g4_v2 judge `
  --evaluation-dir artifacts\g4_v2_preflight `
  --model your-fixed-judge-model `
  --temperature 0 `
  --repetitions 3
```

默认每次评审最多生成 1,200 tokens，可用 `--max-tokens` 下调以控制成本，但正式 run 中必须固定。
`--workers` 控制并发请求数，默认 1；提高前应确认服务端限流，完成项仍由主线程逐条落盘并可续跑。

兼容端点若不支持 `response_format={"type":"json_object"}`，增加 `--no-response-format`；若支持请求 seed，可增加 `--send-seed`。先用 `--max-calls 2` 做付费 API smoke。

每次响应必须通过严格校验：所有评分是 1--5 整数、preference 只能是 `A/B/tie`、confidence 在 0--1、错误 flag 来自冻结集合。非法输出会按 `--max-retries` 重试，最终失败会显式记录，不能静默填补。

## 5. 汇总与人工校准

仅汇总 LLM 结果：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluation.evaluate_g4_v2 summarize `
  --evaluation-dir artifacts\g4_v2_preflight
```

加入人工评分和校准：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluation.evaluate_g4_v2 summarize `
  --evaluation-dir artifacts\g4_v2_preflight `
  --human-ratings artifacts\g4_v2_preflight\human_ratings.csv
```

人工 CSV 使用 `human_ratings_template.csv` 的列；`response_id + evaluator_id` 必须唯一，`overall` 必填。汇总产物包括：

默认完整性门要求每个 response 至少两名评审且至少 20% response 有三重评分；未满足时汇总硬失败。仅 pilot 可显式传入 `--allow-incomplete`，该结果不得作为完整 G4 结论。

- repetition 级和 pair 级 LLM 分数；
- 人工 pair 分数；
- 以 lesson 为簇的 10,000 次 paired bootstrap 95% CI；
- lesson 级配对随机化检验、主端点配对效应量，以及七个次级维度的 Holm 校正；
- 相同 selected action 子集的独立汇总；
- 人工 overall 的 Krippendorff alpha（平方距离）；
- LLM 与人工均分的 Spearman、MAE 和系统性偏差。

只有下列条件同时成立时，LLM 结果才适合提升为主要证据之一：人工校准覆盖目标与基线、相关与误差达到预注册门槛、换位结果稳定、结论方向与人工主端点一致。否则 LLM 结果只作诊断，论文主结论以盲审人工评分为准。

## 6. 公平性与报告规则

- 主比较优先为 LA-IQL vs capacity/budget-matched SFT/BC；Direct LLM 和教育领域提示作为次级比较。
- 固定生成模型、prompt、candidate count、temperature、停止条件和候选池；共享候选 reranker 必须使用完全相同的 candidates。
- 统计单位是 lesson，不把相邻 turn 当作独立样本。
- 报告均值差、95% CI、lesson 数、pair 数和评审一致性，不挑选最佳 seed。
- 次级维度只用于解释，并执行预声明的多重比较校正；不能替换 overall 主端点。
- 当前 preflight 的 30 pair/比较只证明流水线可运行，不证明 G4 成立。

## 7. 测试

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_evaluate_g4_v2 -v
```

测试覆盖 state 严格交集、无交集硬失败、盲化、自动违规检测、A/B 强制换位、JSON/评分校验、断点续跑、显示顺序归一化、人工评分去重、一致性和 LLM--人工校准。

## 8. G4-KG：整轨迹知识建构评测

`G4-KG` 是与上述 fixed-context 发言适切性并列的整课指标。它参考宋宇等（2026）“知识建构”部分：先从完整课堂文本抽取课标知识点、拓展知识点及关系，再由确定性代码计算知识图谱指标。入口为 `scripts/evaluation/evaluate_g4_knowledge_graph.py`，冻结契约为 `baselines/contracts/g4_knowledge_graph_v1.json`。

论文对应的三个核心指标为：

- `entity_density`：无向简单投影中，每个实体平均直接连接的不同邻居数；
- `relation_type_density`：每个实体平均涉及的不同规范关系类型数；
- `mean_shortest_path_length`：最大连通分量中的平均最短路径长度，同时报告连通覆盖，避免对断裂图作误导解释。

辅助解释指标包括课标实体比例、拓展实体比例、跨学科边比例和最大连通分量比例。它们分别描述课程聚焦、知识延展、跨学科整合和网络连通性。所有指标均分别报告，不合成“总分”：实体更多或路径更长并不天然代表教学更好。

抽取器使用 `.env` 中的 `DEEPSEEK_API_KEY` 和 `DEEPSEEK_BASE_URL`。每个节点和边必须引用发言编号及逐字证据片段；不存在于原发言的证据会导致该次抽取失败并重试。缓存同时绑定文本 hash、模型、prompt 和冻结契约，正式运行可安全续跑。

先做两次调用的真实 API 冒烟测试：

```powershell
.\baselines\run_g4_knowledge_graph.ps1 `
  -BaselineSystems lora_policy `
  -MaxCalls 2 `
  -OutputDir artifacts\g4_kg_smoke
```

完成 LA-IQL、LoRA Policy 和专家课堂的正式评测：

```powershell
.\baselines\run_g4_knowledge_graph.ps1 `
  -BaselineSystems lora_policy,expert `
  -OutputDir artifacts\g4_kg_formal_100
```

不传 `BaselineSystems` 时，脚本会要求仓库中全部正式 baseline 均完整，然后抽取全部图谱。正式汇总以 lesson 为统计簇，先在 lesson 内对三个 seed 求均值，再执行 10,000 次 lesson bootstrap、配对符号翻转检验和 Holm 校正。主要产物是 `graph_metrics.csv`、`paper_knowledge_construction_table.csv`、`pairwise_summary.csv` 和 `g4_kg_summary.json`。

汇总还会按固定随机种子为每个系统抽取 20 个节点/边，生成不含系统名的 `human_graph_audit_template.csv` 和单独保存的解盲映射 `human_graph_audit_manifest.csv`。正式论文至少应由两名独立标注者核验“证据是否支持该知识项”和“scope/关系是否正确”，报告抽取精度及一致性；在完成这一步前，G4-KG 应标为 LLM 抽取的自动化补充证据，而不是无误差的人工金标准。

测试命令：

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_evaluate_g4_knowledge_graph -v
```
