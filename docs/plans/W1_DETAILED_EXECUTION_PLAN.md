# W1 详细执行方案：冻结数据、协议与实验合同

周期：2026-07-27（周一）至 2026-08-02（周日）  
对应总计划：W1  
本周目标：在不运行正式 test 实验的前提下，把 W2 端到端实现所需的研究、数据和评测约束全部冻结。  
本周硬截止：2026-08-02 20:00  
预计投入：35～45 小时；若只能投入更少时间，优先完成标记为 P0 的任务。

> 当前仓库中可见的是论文、实验结果模板和投稿审计材料，没有可见的数据处理、训练或完整评测代码。因此，本周的成功标准不是产生漂亮的模型结果，而是形成可审计、可执行、不会在后续因口径变化而返工的实验合同。

## 1. 本周完成定义

周日结束时，必须能让另一位研究者仅凭本周产物回答以下问题：

1. 原始语料从哪里来，能否用于训练、评测、论文报告和匿名补充材料？
2. 一条 lesson、topic、turn、action 和 transition 分别如何定义？
3. 31 个动作的顺序、角色映射、`END` 规则和异常标签如何处理？
4. train/validation/test 如何按 lesson 切分，topic-disjoint 规则何时生效？
5. 是否存在 lesson、topic、重复文本、窗口或 rationale 泄漏？
6. RQ1--RQ4 的每项指标如何计算，统计单位是什么？
7. 哪些系统必须比较，哪些配置必须共享，什么是公平比较？
8. W2 的最小 smoke run 需要哪些输入、接口、断言与输出？
9. 使用什么模型、算力和预算，若资源不足先删什么？
10. 哪些事项已冻结，后续若改动应如何记录？

只要其中任一 P0 问题没有证据支持，W1 就不能标记完成。

## 2. 本周产物清单

所有 W1 新记录建议放在 `docs/plans/w1/`；不要把真实敏感数据、身份信息、密钥或受限语料提交到 Git。

| ID | 优先级 | 建议文件 | 内容 | 验收标准 |
|---|---|---|---|---|
| D1 | P0 | `docs/plans/w1/01_data_provenance.md` | 数据名称、版本、来源、许可、访问条件、同意/伦理、去标识化、可发布范围 | 每一项都有证据位置；未知项明确写 `BLOCKED`、负责人和解决日期 |
| D2 | P0 | `docs/plans/w1/02_action_schema.csv` | `action_id, role, symbol, canonical_name, aliases, is_terminal` | 恰好 31 行数据；ID 唯一且连续；只有一个 `END` |
| D3 | P0 | `docs/plans/w1/03_split_protocol.md` | lesson/topic 分组、随机种子、分层规则、冲突处理和 test 冻结规则 | 相同输入和 seed 必须得到相同 split；禁止 turn-level 随机切分 |
| D4 | P0 | `docs/plans/w1/04_data_audit_report.md` | counts、缺失、重复、异常、标签频率、split overlap 和泄漏审计 | 所有审计项有数值；任何失败项有处理决定 |
| D5 | P0 | `docs/plans/w1/05_metric_spec.md` | G1--G4 指标公式、输入、聚合单位、方向、边界情况和测试样例 | 两名实现者不会因文字歧义得到不同结果 |
| D6 | P0 | `docs/plans/w1/06_experiment_matrix.csv` | 系统、组件、训练/推理差异、seed、预算、主/次指标 | 覆盖主系统、强基线和关键消融；公平性约束可逐行核对 |
| D7 | P0 | `docs/plans/w1/07_compute_budget.md` | 模型 revision、GPU、显存、时长、存储、API/人评预算和降级顺序 | 估算依据明确；P0 实验在可用资源内 |
| D8 | P0 | `docs/plans/w1/08_w2_smoke_contract.md` | 数据接口、模型接口、运行步骤、断言、日志格式和成功条件 | W2 可直接照此实现，不需要重新决定核心口径 |
| D9 | P1 | `docs/plans/w1/09_risk_register.md` | 风险、概率、影响、触发信号、缓解方案、负责人 | 覆盖数据、方法、算力、人评、匿名化和时间风险 |
| D10 | P0 | `docs/plans/w1/10_freeze_record.md` | 冻结项、未决项、变更规则、Go/No-Go 结论 | 周日签字/确认；所有 `BLOCKED` 均有明确后续动作 |

## 3. 每日执行安排

### Day 1：07-27，研究问题与主张冻结

目标：把论文想证明的内容转换成可证伪的实验陈述。

任务：

- [ ] P0 阅读当前 `main.tex` 的 abstract、contributions、RQ1--RQ4、metrics、limitations。
- [ ] P0 为每个 RQ 写出：比较对象、操纵变量、主指标、统计单位、预期证据、失败时如何收缩主张。
- [ ] P0 指定唯一的主自动端点：G2 的 action-pattern Jensen--Shannon divergence。
- [ ] P0 指定主要人评端点：G3 action support、G4 classroom appropriateness。
- [ ] P0 区分确认性分析与探索性分析，禁止事后把最有利的指标升级为主指标。
- [ ] P0 冻结最小投稿系统集合：
  - Direct role-conditioned LLM；
  - role-based multi-agent LLM；
  - SFT / behavioral cloning；
  - role LLM + LM-likelihood re-ranking；
  - LA-IQL。
- [ ] P0 冻结关键消融：w/o IQ-Learn、w/o rationale、w/o Q-value reranking。
- [ ] P1 补充消融：w/o consistency、w/o policy-role decoupling。

当日产物：

- `05_metric_spec.md` 的 RQ→证据矩阵初稿。
- `06_experiment_matrix.csv` 初稿。

通过条件：

- 每个 contribution 至少对应一项可量化比较。
- 不能把“更 diverse”直接等同于“更 expert-like”。
- 不能用 classroom appropriateness 推导真实教育效果。
- 如果 LA-IQL 不优于 SFT/BC，已提前写好可接受的主张收缩路径。

建议 RQ→证据矩阵：

| RQ | 核心比较 | 主证据 | 必要控制 | 失败时处理 |
|---|---|---|---|---|
| RQ1 | LA-IQL vs SFT/BC 与 direct generation | held-out JS divergence；同时报告 G1 | 相同 split、seed、预算；逐 lesson 配对 | 收缩“提升”主张，转向分析或负结果 |
| RQ2 | Full vs 关键消融 | paired 差值、CI、效应量 | 相同候选集、prompt、seed | 不把收益归因于不受支持的组件 |
| RQ3 | 原 rationale vs mask/shuffle/remove/paraphrase/counterfactual | masked R-only F1、`Delta_sim`、action support、干预诊断 | 独立预测器；lesson-disjoint 训练 | 删除 faithfulness 表述 |
| RQ4 | action-level 改进能否保留到 utterance | classroom appropriateness 人评 | 匿名、随机、配对、相同语境 | 仅声称 policy-level 改进 |

### Day 2：07-28，数据来源、伦理与 schema 冻结

目标：确认数据可合法、可审计地支持论文，并把 31 类动作空间机器可读化。

任务：

- [ ] P0 定位真实数据目录、数据版本或快照；记录路径，但不要把受限绝对路径写入公开材料。
- [ ] P0 收集数据主页、论文、license、访问协议、consent/ethics 文档和去标识化说明。
- [ ] P0 分别判断下列权限：本地研究使用、模型训练、论文统计报告、示例展示、衍生标注发布、原文发布。
- [ ] P0 记录语料是否包含未成年人、姓名、学校、教师、地点或其他间接身份线索。
- [ ] P0 建立 31 类动作表；把论文中的 15 symbols×2 roles+`END` 转成固定 ID。
- [ ] P0 明确 symbol 大小写、别名、未知标签、复合标签、缺失角色和非法 role-symbol 组合的处理。
- [ ] P0 明确 `END` 是原始标注还是后处理生成，以及每个 lesson 是否只能有一个终止动作。
- [ ] P1 抽查每类至少 5 个样本；低频类若不足 5 个则全查。

当日产物：

- `01_data_provenance.md`。
- `02_action_schema.csv`。

通过条件：

- license/consent 无法确认时必须标记 `BLOCKED`，不能写“应该允许”。
- schema 恰好为 31 类，且训练、评测、论文三处使用同一排序。
- 去标识化规则不仅覆盖姓名，也覆盖学校、地点、时间和罕见上下文组合。

`01_data_provenance.md` 最少字段：

```text
Dataset name:
Version/snapshot/hash:
Primary source:
Local custodian:
License:
Access agreement:
Consent/ethics evidence:
Contains minors:
De-identification status:
Allowed for training:
Allowed for aggregate reporting:
Allowed for verbatim examples:
Allowed for derived annotations:
Allowed for redistribution:
Evidence locations:
Unresolved items:
Owner and resolution date:
```

### Day 3：07-29，切分协议与泄漏防线

目标：在看 test 结果之前冻结 lesson-level、尽可能 topic-disjoint 的切分。

任务：

- [ ] P0 定义稳定的 `lesson_id` 和规范化 `topic_id`。
- [ ] P0 明确 topic metadata 缺失、同义 topic、跨 lesson 复用 topic 时的处理。
- [ ] P0 冻结 train/validation/test 比例或 lesson 数量；若论文继续使用 50 lessons，记录精确分配。
- [ ] P0 选择并记录 split seed；seed 只能因实现错误更换，不能因结果不好更换。
- [ ] P0 优先以 topic group 为单位切分；若无法完全 topic-disjoint，定义最小化 topic overlap 的确定性算法。
- [ ] P0 规定所有窗口、rationale 和 transition 必须继承 lesson split。
- [ ] P0 规定 test 只允许在配置冻结后开启；记录第一次访问 test 的日期、原因和 commit。
- [ ] P0 设计以下泄漏检查：
  - lesson ID 交集；
  - topic ID 交集；
  - normalized exact utterance overlap；
  - 高相似文本/模板重复；
  - 同一对话窗口跨 split；
  - rationale 中 action symbol/canonical name/alias 泄漏；
  - 由 test 生成的缓存、候选或 embedding 被训练阶段读取。
- [ ] P1 评估按 role/action 分层后各 split 的类别覆盖，特别关注稀有动作和 `END`。

当日产物：

- `03_split_protocol.md`。
- `04_data_audit_report.md` 的泄漏检查框架。

通过条件：

- 同一 lesson 的任何派生对象不得跨 split。
- 切分算法是确定性的，可由输入 manifest+seed 重建。
- 所有 topic overlap 都逐项解释，而不是只汇报一个百分比。
- test 访问规则和违规处理已经写入冻结记录。

推荐切分优先级：

1. 先按规范化 topic 分组；
2. 再在 topic group 内保持 lesson 完整；
3. 优化各 split 的 lesson 数和 action 分布；
4. 绝不为了类别平衡拆分 lesson；
5. 若完全 topic-disjoint 不可行，保存冲突清单并在论文中披露。

### Day 4：07-30，数据审计与 transition 定义

目标：得到能够进入模型的确定性数据定义和完整统计。

任务：

- [ ] P0 统计全量及各 split 的 lessons、turns、topics、transitions。
- [ ] P0 统计 31 类 action 的 count、比例、出现 lesson 数和零覆盖 split。
- [ ] P0 审计空 utterance、未知 role、未知 symbol、重复 turn、时间顺序异常、过短 lesson。
- [ ] P0 明确 state 构造：
  - 前两条 utterances 不足时如何 padding；
  - 前两条 actions 不足时如何表示；
  - 当前 speaker role 是否显式给出；
  - 文本规范化是否发生在切分前；
  - token 截断发生在何处。
- [ ] P0 明确 transition 构造：
  - `s_t`、`a_t`、`s_{t+1}` 的精确定义；
  - 首个有效 t；
  - lesson 末尾 `END` 的生成；
  - terminal 时 `V(x_{t+1})=0`；
  - rationale 是离线固定标注还是运行时生成。
- [ ] P0 定义 rationale 标签泄漏词表的来源：symbol、canonical name、aliases、角色组合和确定性模板。
- [ ] P1 抽查至少 30 条 transitions，覆盖首步、中间步、末步、低频类和异常样本。

当日产物：

- 完整 `04_data_audit_report.md`。
- `03_split_protocol.md` 的 transition 章节。

通过条件：

- 统计可追溯到同一数据快照。
- `sum(action_count)=transition_count`，除非报告中明确解释例外。
- `END` count 与有效 lesson 数一致，除非报告中列出例外。
- 抽查样本中 `s_t→a_t→s_{t+1}` 无 off-by-one 错误。

必须写入报告的断言：

```text
lesson IDs are unique
train_lesson_ids ∩ validation_lesson_ids = ∅
train_lesson_ids ∩ test_lesson_ids = ∅
validation_lesson_ids ∩ test_lesson_ids = ∅
all action IDs are in [0, 30]
there is exactly one END action in the schema
every derived window inherits exactly one lesson split
every nonterminal transition has a valid successor
terminal transitions use zero next-state value
```

### Day 5：07-31，指标、统计与公平比较合同

目标：先冻结计算规则，再看模型差异。

任务：

- [ ] P0 对每项指标记录：数学定义、输入对象、聚合层级、平滑、方向、空样本处理和参考实现测试。
- [ ] P0 G1 至少冻结：
  - action Distinct-2；
  - two-step cycle rate；
  - empirical action entropy；
  - expert-pattern coverage@20。
- [ ] P0 G2 至少冻结：
  - action-pattern JS divergence（主自动端点）；
  - held-out next-action Macro-F1；
  - transition-matrix distance；
  - expert support of generated action n-grams。
- [ ] P0 G3 冻结：
  - mask 规则；
  - state-only、rationale-only、state+rationale 输入；
  - `Delta_sim`；
  - majority 与 shuffled controls；
  - remove/paraphrase/counterfactual 干预输出。
- [ ] P0 G4 冻结人评维度、1～5 anchor、主比较和聚合方式；本周只冻结协议，不使用 test 输出。
- [ ] P0 统计单位设为 lesson；定义 paired lesson-level bootstrap、CI 水平、bootstrap 次数和 seed。
- [ ] P0 冻结至少 3 个模型 seed；区分 split seed、training seed、generation seed、bootstrap seed。
- [ ] P0 定义多重比较校正和 effect size。
- [ ] P0 定义共享条件：候选集、prompt、candidate count、temperature、top-p、max tokens、stopping、tie-break 和预算。
- [ ] P1 为每个指标手工构造 2～3 个极小样例并计算期望值，供 W2 单元测试使用。

当日产物：

- 完整 `05_metric_spec.md`。
- 完整 `06_experiment_matrix.csv`。

通过条件：

- 指标实现不能读取系统名称决定计算方式。
- expert row 被明确标记为描述性参考，而不是模型。
- Distinct 指标不单独作为更优政策的证据。
- 所有 reranking 方法使用完全相同的候选集合。
- Macro-F1 的 label set 固定为全部 31 类，并明确零支持类处理。

实验矩阵至少包含：

| System | Train objective | Rationale | Consistency | Selector | Role model | P0/P1 |
|---|---|---|---|---|---|---|
| Direct role-conditioned LLM | none | no | no | LM generation | shared/fixed | P0 |
| Role-based multi-agent LLM | none | no | no | role-agent generation | shared/fixed | P0 |
| SFT / BC | LM+action MLE | as configured | as configured | policy/LM | shared/fixed | P0 |
| LM-likelihood rerank | same proposal pool | no policy Q | no | LM likelihood | shared/fixed | P0 |
| LA-IQL | LM+policy+consistency+IQL | yes | yes | Q value | shared/fixed | P0 |
| w/o IQ-Learn | remove IQL | yes | yes | Q/policy score | shared/fixed | P0 |
| w/o rationale | matched otherwise | no | adjusted | Q/policy score | shared/fixed | P0 |
| w/o Q-rerank | same trained model | yes | yes | non-Q selector | shared/fixed | P0 |

### Day 6：08-01，模型、算力、预算与 W2 接口

目标：让 W2 能以最小成本验证整个链路，而不是直接启动昂贵正式实验。

任务：

- [ ] P0 列出 policy model、role model 和独立 G3 predictor 的完整 checkpoint 名称与 immutable revision。
- [ ] P0 记录 tokenizer、精度、量化、LoRA target modules、最大上下文和许可证。
- [ ] P0 盘点 GPU 型号/数量/显存、CPU、RAM、磁盘、可用时段和并发限制。
- [ ] P0 估算每个 P0 系统的训练小时、推理小时、生成 tokens、存储和 API 成本；写明估算依据。
- [ ] P0 设定资源降级顺序：
  1. 先删除 P2；
  2. 再删除 P1 消融；
  3. 降低 pilot 数据量和候选数；
  4. 不削减主系统的预声明 seeds 和主比较公平性。
- [ ] P0 定义 W2 smoke 数据：2～3 lessons，至少覆盖 8 个普通动作、两个角色和 `END`；不得用于最终结果。
- [ ] P0 定义统一数据记录结构：
  - transition record；
  - generated rationale；
  - action logits/Q values；
  - candidate action/utterance；
  - selected candidate；
  - run metadata。
- [ ] P0 定义 W2 必须通过的断言、最小命令接口和 artifact 目录结构。
- [ ] P1 预留失败恢复：checkpoint frequency、resume、缓存失效规则和磁盘上限。

当日产物：

- `07_compute_budget.md`。
- `08_w2_smoke_contract.md`。

通过条件：

- checkpoint 不能只写可漂移的别名，如 `latest`。
- P0 总预算不超过实际资源；若超过，当天完成降级。
- smoke run 覆盖从 transition 到最终 metrics 的全链路。
- 每个输出数字都能追溯到 run ID、配置和原始预测。

推荐 artifact 结构：

```text
artifacts/
  <run_id>/
    config.yaml
    environment.txt
    data_manifest.json
    train_log.jsonl
    predictions.jsonl
    lesson_metrics.csv
    aggregate_metrics.json
    checks.json
```

建议 `<run_id>` 至少编码：

```text
YYYYMMDD-system-datahash-seed-shortcommit
```

### Day 7：08-02，独立复核、冻结与 Go/No-Go

目标：发现协议内部矛盾，冻结 W2 输入。

任务：

- [ ] P0 由未起草对应文件的人交叉复核 D1--D8；若只有一位作者，间隔半天后按清单逆序复核。
- [ ] P0 从数据快照随机抽 10 条记录，手工追踪 raw turn→action→transition→split。
- [ ] P0 用指标极小样例手算并与预期值核对。
- [ ] P0 核对 `main.tex` 中的数据、动作空间、state 和评测描述是否与冻结合同一致；本周只记录差异，不修改原稿。
- [ ] P0 把所有差异写入 `10_freeze_record.md` 的“论文待改项”，留到结果稳定后处理。
- [ ] P0 完成风险登记、负责人、解决日期和升级条件。
- [ ] P0 作出 Go/No-Go 决策。

当日产物：

- `09_risk_register.md`。
- `10_freeze_record.md`。
- W1 一页总结。

Go 条件（必须全部满足）：

- [ ] 数据使用与报告权限已确认，或已确定合规的受限数据方案。
- [ ] 31 类 schema、split 和 transition 定义均已冻结。
- [ ] split overlap 与派生数据泄漏审计通过。
- [ ] counts 和 action frequency 已产出，无未解释的严重异常。
- [ ] RQ→指标→系统→统计检验形成闭环。
- [ ] P0 实验适配可用算力和预算。
- [ ] W2 smoke contract 无关键空项。
- [ ] 所有未决事项都有负责人和明确日期。

No-Go 触发项：

- 数据许可、consent 或去标识化无法确认；
- lesson identity 不可靠，无法阻止跨 split 泄漏；
- action schema 不能稳定映射到 31 类；
- P0 计算预算明显不可行且尚未降级；
- test 已被用于选模型、prompt 或超参但没有可审计记录；
- 方法定义与实际可实现接口存在根本矛盾。

No-Go 后动作：

1. 不进入正式训练；
2. 将阻断项、证据、负责人和最晚解决日期写入冻结记录；
3. 只允许进行不接触 test 的实现 smoke test；
4. 阻断项解决后重新执行 Day 7 审核。

## 4. W1 冻结规则

下列项目在周日后视为冻结：

- 数据快照与 manifest；
- action ID 顺序与标签映射；
- split 算法、split seed 和 lesson membership；
- 主/次指标及聚合方式；
- 主比较与关键消融；
- 模型 seeds；
- 候选预算和公平比较条件；
- test 访问规则；
- W2 smoke 成功标准。

冻结后允许修改的情况：

- 明确的实现 bug；
- 数据合规或隐私问题；
- 会使指标数学定义错误的问题；
- 无法执行的资源约束。

每次修改必须记录：

```text
Change ID:
Date:
Old value:
New value:
Reason:
Evidence:
Affected runs:
Does this invalidate test access:
Approver:
```

不能接受的修改理由：

- 某个 seed 结果不好；
- 某个指标不显著；
- test 上另一种切分或 prompt 更好；
- 为了让主表看起来更整齐。

## 5. 本周风险登记初始项

| 风险 | 概率 | 影响 | 最早信号 | W1 缓解措施 |
|---|---|---|---|---|
| 数据许可或未成年人 consent 证据不足 | 中 | 极高 | 找不到原始协议或联系人 | Day 2 标记 BLOCKED；只做本地受限研究；禁止公开文本 |
| 50 lessons 难以同时 topic-disjoint 和类别均衡 | 高 | 高 | 稀有类集中于少量 topics | 优先 lesson/topic 隔离；披露不平衡；使用 Macro-F1 和 per-class 结果 |
| 31 类映射与原始标签不一致 | 中 | 高 | 未知/复合标签或角色缺失 | 固定 schema、异常清单和抽查 |
| rationale 存在显式标签泄漏 | 高 | 高 | 含 symbol、canonical name 或固定模板 | W1 建泄漏词表；W2 加 mask 测试 |
| LA-IQL 与 SFT 的预算不公平 | 中 | 高 | 训练步数、候选数或 backbone 不同 | 实验矩阵逐字段对齐并披露偏差 |
| 算力不足以支持全系统×多 seed | 中 | 高 | W1 预算已超可用 GPU 小时 | 优先 P0；取消 P2/P1，不牺牲主比较 |
| test 被过早查看 | 中 | 高 | 日志中出现 test metrics | 访问登记；分离路径和配置；冻结前禁止 test |
| 当前论文主张大于单语料证据 | 高 | 中 | 通用/长时序表述无跨域证据 | 预写主张收缩规则，W8 依据结果修改 |

## 6. W1 周报模板

```markdown
# W1 周报

## 结论
- Decision: GO / NO-GO
- Date:
- Reviewer:

## 已完成
- [ ] D1
- [ ] D2
- [ ] D3
- [ ] D4
- [ ] D5
- [ ] D6
- [ ] D7
- [ ] D8
- [ ] D9
- [ ] D10

## 关键数据
- Lessons:
- Turns:
- Topics:
- Transitions:
- Train/Validation/Test:
- Zero-support actions by split:
- Topic overlaps:
- Exact/near duplicate overlaps:

## 已冻结
- Data snapshot:
- Action schema:
- Split seed:
- Model seeds:
- Primary endpoint:
- Bootstrap config:
- Candidate budget:

## 阻断项
| Item | Evidence | Owner | Due date | Impact |
|---|---|---|---|---|

## 与当前论文描述的差异
| Paper statement | Frozen evidence/protocol | Later action |
|---|---|---|

## W2 第一条命令/入口
- Entry point:
- Smoke data:
- Expected artifacts:
- Pass criteria:
```

## 7. 最省时执行顺序

如果本周时间紧张，按以下顺序工作：

1. 数据许可与去标识化；
2. action schema；
3. lesson/topic split 与泄漏审计；
4. counts、频率和 transition 抽查；
5. 主指标与实验矩阵；
6. 算力预算；
7. W2 smoke contract；
8. 风险登记与格式整理。

不要把时间优先用于：

- 润色 abstract 或 related work；
- 新增模型或第二数据集；
- 在 test split 上试 prompt；
- 大规模超参搜索；
- 在数据和指标未冻结前启动正式多 seed 训练。
