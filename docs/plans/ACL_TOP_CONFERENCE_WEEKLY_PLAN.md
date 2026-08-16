# LA-IQL 顶会投稿逐周计划

更新时间：2026-07-26  
首要目标：在 **2026-09-27 前形成可投稿、可复现、论证闭环的完整版本**。  
外部截止：NAACL 2027 经 ARR 投稿，官方当前公布截止时间为 **2026-10-12 23:59 AoE**。  
缓冲期：2026-09-28 至 2026-10-11，仅用于补漏、复现、合作者审阅和投稿审计，不再引入新研究方向。

> 本计划根据当前 `main.tex`、`experimental_results.tex`、实验记录模板和投稿检查表制定。核心原则是尽早验证论文的中心主张，而不是先扩写文字。

## 1. 当前状态与最短关键路径

### 已具备

- 问题定义、LA-IQL 方法、四个研究问题（RQ1--RQ4）和 G1--G4 评测框架已成形。
- ACL review 模板、匿名化、Limitations、Ethical Considerations 和自动审计基础已经准备。
- API 基线与 expert corpus 已有一组 G1 描述性结果。
- 结果表、实验记录字段和投稿检查项已有明确占位。

### 阻碍投稿的关键缺口

1. `experimental_results.tex` 的数据统计、主结果、消融、G3 和人评仍为 `XX`。
2. 核心方法尚缺完整的多种子证据，无法判断 offline IQ-Learn 是否真正优于 SFT/BC。
3. 缺少公平的共享候选集对照，尚不能把收益归因于 Q-value re-ranking。
4. G3 需要泄漏过滤、独立预测器、shuffle/paraphrase/counterfactual 干预和人工 action-support 评估。
5. 数据许可、同意、去标识化、硬件、成本和复现信息尚未闭合。
6. 论文当前对“通用框架”和长时序价值的表述较强；若实验只覆盖单一课堂语料，最终必须根据结果收紧主张。

### 最短关键路径

**冻结协议 → 数据与评测流水线 → 单种子最小判定实验 → 核心多种子实验 → 关键消融/G3 → 人评 → 结果写作 → 复现与投稿审计**

任何非关键扩展（新模型家族、新数据集、大规模超参搜索、额外可视化）只有在关键路径按期完成后才启动。

## 2. 每周计划

| 周次 | 日期 | 核心目标 | 必须完成的可验收产物 | 周末决策门 |
|---|---|---|---|---|
| W1 | 07-27～08-02 | 冻结研究问题、数据切分与评测协议 | 数据 provenance；lesson/topic-disjoint 切分；split counts 与 action frequencies；数据泄漏检查；指标公式与评测脚本测试；模型/算力/预算清单；实验矩阵和统一配置 | 若数据许可或切分无法审计，立即降级为“受限数据、不可发布”方案并在论文中明确；不得继续模糊处理 |
| W2 | 08-03～08-09 | 打通端到端最小流水线 | 在小样本上完成 SFT/BC、LA-IQL、生成、共享候选集 rerank、G1/G2 计算和日志归档；验证 `END`、TD target、rationale span pooling 与 action-template scoring；保存一份可从零复现的 smoke run | 若 LA-IQL 训练不稳定，优先修目标函数和实现，不做大规模运行 |
| W3 | 08-10～08-16 | 得到首个可判定的单种子结果 | Direct LLM、multi-agent、SFT/BC、LM-likelihood rerank、LA-IQL 的同切分单种子结果；逐 lesson 输出；训练曲线；错误分析；运行成本估计 | 若 LA-IQL 在主指标 JS divergence 上不优于 SFT/BC，进入“诊断周”：检查实现、候选覆盖率、损失权重和中心主张，禁止仅靠挑 seed |
| W4 | 08-17～08-23 | 完成核心系统多种子实验 | 对主表至少 3 个预先固定 seed；均值/标准差；lesson-level paired bootstrap CI；效应量；多重比较校正；固定 test 首次开启日期和全部配置 | 只有当核心提升稳定且有实际效应时，保留“方法改进”主张；否则将论文重构为负结果、分析型或更窄主张 |
| W5 | 08-24～08-30 | 完成高信息量消融与归因 | Full、w/o IQ-Learn、w/o rationale、w/o consistency、w/o Q-rerank；共享切分、seed、prompt、候选集和预算；训练型组件与推理型组件分开归因 | 优先回答 RQ2。若算力不足，保留 w/o IQ-Learn、w/o rationale、w/o Q-rerank 三项，其他降至附录或单种子诊断 |
| W6 | 08-31～09-06 | 完成 G3 自动评测与干预 | rationale 泄漏词表与掩码审计；state-only、rationale-only、state+rationale 独立预测器；`Delta_sim`；majority/shuffled controls；remove/paraphrase/counterfactual intervention；per-class confusion matrix | 若掩码后效果消失或策略对反事实 rationale 不敏感，不得宣称 rationale faithful；改称可读中间表征并明确局限 |
| W7 | 09-07～09-13 | 冻结全部自动结果并启动盲审人评 | 自动结果最终表；人评说明、尺度锚点、样本量与功效/精度依据；随机化、匿名化、质量控制、排除规则、报酬和伦理审批/豁免记录；pilot 后冻结协议并开始正式标注 | 人评协议冻结后不根据结果改指标或样本筛选；若招募受阻，立即缩小系统数但保留预注册主比较 |
| W8 | 09-14～09-20 | 完成人评并形成完整结果稿 | 人评完成；agreement、CI、paired tests；预先定义规则选出一个成功和一个失败案例；填完 `experimental_results.tex` 所需的全部真实值；完成 RQ1--RQ4 逐项结论 | 所有结论必须能指向表格或统计证据；删除无证据的教育效果、通用性和因果解释表述 |
| W9 | 09-21～09-27 | 形成内部投稿版（硬冻结） | 完整论文 PDF；重写 abstract/introduction/conclusion 使其与结果一致；补 implementation、compute、data/ethics、failure analysis；匿名代码/补充材料草案；合作者完整审阅；无 `XX` | **09-27 Go/No-Go**：结果闭环、论文可独立理解、复现材料齐备才进入投稿缓冲；否则明确推迟到下一 ARR cycle，不仓促提交 |
| W10 | 09-28～10-04 | 独立复现与强审稿模拟 | 从干净环境复现关键表；逐项核对 artifact→数字→表格；两位内部读者分别做“方法正确性”和“ACL 审稿人”审读；修复高风险问题；完成 Responsible NLP Checklist 初稿 | 不新增模型或指标；只修复会改变可信度、可复现性、清晰度和 desk-reject 风险的问题 |
| W11 | 10-05～10-11 | 最终审计与提前提交 | 最终 `pubcheck`；页数、字体、匿名性、引用、附录双栏、外链、作者 OpenReview profile 与 reviewer registration 要求检查；严格按 manifest 生成匿名 source archive；逐页人工检查；10-10 前完成可上传包，10-11 前完成上传演练 | 所有作者签字确认作者顺序、声明、投稿版本和审稿义务；发现阻断项则回滚到上一已验证版本 |
| 截止日 | 10-12 | 只处理上传与平台异常 | 最终 PDF/source/checklist 提交记录；本地保存 hash、时间戳和最终 artifacts | 不在截止日改实验、主张或排版结构；目标是在截止前至少 24 小时完成正式提交 |

## 3. 实验优先级与最小可投稿集合

### P0：必须完成

- 可审计的 lesson-level 切分、数据许可和去标识化说明。
- SFT/BC 与 LA-IQL 的公平比较，至少 3 个预先固定 seed。
- 主指标：held-out action-pattern JS divergence，配 paired lesson-level uncertainty。
- 共享候选集上的 LM-likelihood vs Q-value reranking。
- 三个关键消融：w/o IQ-Learn、w/o rationale、w/o Q-reranking。
- G3 泄漏控制、`Delta_sim`、shuffled rationale 和至少一组意义改变干预。
- G4 盲审人评，包含课堂适切性；G3 包含 action support。
- 硬件、训练/推理时间、参数、超参、随机种子、生成量和失败运行口径。

### P1：时间允许应完成

- w/o consistency、w/o policy-role decoupling。
- 更完整的 G1 指标、per-class 结果、confusion matrices。
- paraphrase 稳定性与 counterfactual intended-action uplift 的完整诊断。
- 失败类型体系和候选覆盖率分析。

### P2：仅在 W8 前 P0 全部完成后考虑

- 第二数据集或第二领域验证。
- 更多 backbone、更多候选数量或大规模超参搜索。
- 额外可视化和非核心自动指标。

## 4. 运行与记录纪律

- 每个 run 必须记录：commit/hash、数据版本、split seed、模型 immutable revision、全部超参、随机种子、硬件、起止时间、输出 artifact 路径和失败原因。
- test split 只在协议与超参冻结后开启一次；此前所有选择只使用 train/validation。
- 统一保存逐 lesson 输出，统计检验以 lesson 为重采样单位，不能把相邻 turn 当独立样本。
- 所有方法共享候选预算、prompt、停止规则和 decoding；任何差异都写入偏差说明。
- 不汇报“最佳 seed”；主表汇报预声明 seeds 的均值、标准差、置信区间和效应量。
- 每周日生成一页状态：已完成产物、失败实验、下周 P0、算力余量、是否触发止损。

## 5. 快速止损规则

1. **W3 无稳定端到端结果**：暂停新实验，集中修复实现与数据，不进入多种子运行。
2. **W4 主指标无可信提升**：先做实现审计和误差分析；仍无提升则收缩方法主张，不靠增加指标制造优势。
3. **W6 rationale 信号依赖标签泄漏**：删除 faithfulness 表述，把 rationale 定位为受监督的可读中间变量。
4. **W7 人评无法按伦理与报酬要求启动**：减少比较系统和样本量，保留主比较并如实报告精度限制；不可用非盲自评替代。
5. **W9 尚有核心 `XX` 或不可复现数字**：不冲刺 10-12；转投后续 ARR cycle。

## 6. 每周建议工作节奏

- 周一：冻结本周问题、配置和验收标准。
- 周二至周四：集中运行与实现；每天结束核对日志和 artifacts。
- 周五：统计分析、误差分析和表格更新。
- 周六：补失败项、写对应论文段落。
- 周日：独立复核、备份并执行 Go/No-Go；不在未诊断的情况下盲目启动更多 runs。

## 7. 顶会质量判断标准

到 09-27，论文至少应能清楚回答以下问题：

1. 相比强 SFT/BC，LA-IQL 在主要 expert-alignment 指标上是否有稳定、实质且带不确定性的提升？
2. 提升究竟来自 offline IQ-Learn、rationale、candidate generation 还是 Q-reranking？
3. rationale 在去除标签泄漏后是否仍含动作相关信息，策略是否对其语义改变敏感？
4. action-level 收益能否保留为自然、适切的课堂 utterance，而非只改善标签分布？
5. 贡献边界是否诚实：单语料课堂实例能支持什么，不能支持什么？
6. 另一位研究者能否从匿名材料重现主表，并追踪每个数字到冻结 artifact？

只有这六点形成闭环，论文才应按 ACL/NAACL 顶会标准提交。

