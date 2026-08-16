# G4：语境适切性的低资源完备测试方法

## 1. 测试目标

G4 检验策略动作被语言模型实现后，是否仍然：

1. 忠实实现 selected action；
2. 与当前课堂上下文、角色和话题相符；
3. 避免语言层面的冗余；
4. 产生实质知识交换。

开放式课堂回应存在多个正确表述，因此主端点是盲审 classroom appropriateness（1–5）；自动指标用于筛查和诊断，不能取代主判断。

## 2. 低资源总体方案

### 2.1 最大化复用

复用 G1/G2 已生成的同一批输出以及候选缓存，不重新调用 role LLM。每条记录至少包含：

```text
lesson_id, turn_id, state, role, topic,
selected_action, selected_utterance,
all_candidate_actions, all_candidate_utterances,
system_id, seed
```

动作—话语一致性分类器可复用 G3 的冻结 encoder，只增加一个线性 action head。冗余用局部 n-gram/embedding 缓存计算。知识指标先用廉价规则或已有抽取器；只有主比较才人工抽查。

### 2.2 证据阶梯

- L0：格式、角色、空输出和重复检测；
- L1：自动一致性、冗余、知识交换；
- L2：10–20 项 rubric pilot；
- L3：仅核心系统的正式盲审。

自动失败可阻止非核心配置进入昂贵人评，但不能据此删除预声明主系统的结果。

## 3. 自动指标

### 3.1 Action–Utterance consistency

训练一个与生成系统独立的 31-way utterance action classifier，输入为 state+utterance，输出实现的 action \(\tilde a\)。报告：

- Macro-F1(\(\tilde a\), selected action)；
- Accuracy；
- selected-action probability；
- per-class confusion matrix。

分类器训练数据与 evaluation lessons 必须 disjoint。固定 31 类，零支持规则与 G2 相同。主自动项为 Macro-F1，越高越好。为避免分类器自身偏差，随机抽取预测一致、预测不一致各一部分做人工核验。

### 3.2 Redundancy

同时测表面与语义近重复：

1. `Local lexical redundancy`：当前 utterance 与最近同角色 \(k=3\) 条 utterances 的 token 3-gram Jaccard 最大值；
2. `Semantic redundancy rate`：冻结 encoder 余弦相似度超过开发集预声明阈值 \(\tau\) 的 turn 比例；
3. `Exact normalized repetition`：规范化后与历史 utterance 完全相同的比例。

越低越好。阈值 \(\tau\) 通过不进入正式结果的 pilot 人工标注确定，不能看系统 test 差异后调整。

### 3.3 Classroom constraint violations

用确定性规则统计：

- role 颠倒或自称冲突；
- 偏离给定 topic 的显式实体；
- 输出为空、截断、schema 泄漏；
- 不当内容/不可执行指令；
- 在当前 state 重复已经回答的问题。

主报告“至少一个严重 violation 的 turn 比例”。规则命中必须人工抽查精确率；低精确率规则仅作为审计，不进系统比较。

### 3.4 Substantive knowledge exchange

若项目已有实体/关系抽取器，冻结版本后报告：

- unique domain entities per 100 tokens；
- valid relations per 100 tokens；
- 相邻轮新增而非重复的实体/关系比例。

为节省成本，只对主比较运行抽取器，并随机人工核验至少一小批 precision。密度越高不必然越好；脱离话题的实体堆砌应由 appropriateness 和 violation 指标惩罚。若抽取器在本数据上的人工 precision 不足预声明门槛，则这些值降级为探索性结果。

BLEU/ROUGE/BERTScore 只在已有参考且可零额外成本时报告为附录诊断，不作为 G4 结论依据。

## 4. 自动评测伪代码

```text
ALGORITHM EvaluateG4Automatic(records, action_classifier, encoder, tau):
    REQUIRE records are sorted by lesson and turn
    results <- []

    FOR each record r:
        predicted_action, probs <- action_classifier(r.state, r.utterance)
        prior_same_role <- last_k_same_role_utterances(r, k=3)

        lexical_red <- max_jaccard_3gram(r.utterance, prior_same_role)
        semantic_red <- any(
            cosine(encode(r.utterance), encode(u)) >= tau
            for u in prior_same_role)
        exact_red <- normalized(r.utterance) in normalized(prior_same_role)
        violations <- deterministic_constraint_checks(r)

        save selected action, predicted action, selected probability,
             lexical_red, semantic_red, exact_red, violations

    consistency_f1 <- MacroF1_31(predicted_action, selected_action)
    aggregate all rates macro-by-lesson
    RETURN turn table, lesson table, aggregate table

ALGORITHM EvaluateKnowledgeExchange(core_records, frozen_extractor):
    FOR each lesson:
        entities, relations <- frozen_extractor(all utterances)
        valid <- apply_domain_schema_and_confidence_threshold(entities, relations)
        compute unique entities / 100 tokens
        compute valid relations / 100 tokens
        compute new-vs-repeated knowledge ratio by turn
    RETURN lesson-level metrics and audit sample
```

## 5. 主端点：盲审 classroom appropriateness

### 5.1 配对材料

同一 state 下展示一个系统的 selected action 与 utterance；系统名、训练方式、分数全部隐藏。不同系统输出不得同时并排，以免泄漏风格身份；但随机化表应保持同一 state 的配对关系供统计使用。

主问题：

> 这句发言在给定课堂上下文、说话角色、主题和所选 interaction act 下是否恰当？

1–5 锚点：

- 1：明显不合语境/角色/动作，或含严重事实与课堂风险；
- 2：主要意图不合适，需大幅重写；
- 3：基本可用但有明显语境、角色、动作或内容缺陷；
- 4：适切且有内容，仅有轻微问题；
- 5：高度适切，准确实现动作并自然推进知识交流。

次级维度：

- action realization；
- contextual relevance；
- role consistency；
- non-redundancy；
- substantive contribution。

主端点只能是 overall classroom appropriateness，不能事后选择最有利维度。

### 5.2 质量控制

- 先以 10–20 项 pilot 校准锚点，pilot 不进入正式结果；
- 插入少量明显错误与明显合格的 attention checks；
- 每项至少 2 人，至少 20% 项目三重标注；
- 记录教师/教育研究背景、报酬、排除规则；
- 报告 Krippendorff's alpha 或加权 kappa；
- 评审先独立打分，禁止讨论后回填；
- 对顺序、系统、lesson 分层随机化。

若使用 LLM judge，只能作为资源不足时的次优方案：固定 checkpoint、prompt、temperature=0（若支持）、至少 3 次顺序置换，报告 order bias，并用一小批人评校准；不得把未校准 LLM judge 写成人评。

## 6. 最小样本与自适应节约

正式人评只保留 LA-IQL 与最强 SFT/BC 主比较；其他系统优先用自动指标或更小探索样本。抽样按 lesson、action 稀有度、自动一致/不一致分层，使用相同 states 的配对设计。

样本量不写死为任意整数。用 pilot 获得配对差标准差 \(s_d\)，根据目标 95% CI 半宽 \(h\) 估计：

\[
n\approx\left(\frac{1.96s_d}{h}\right)^2.
\]

再按 lesson 聚类设计效应上调。资源有限时允许顺序分批收集，但查看中间结果前必须冻结最大样本、检查点和停止规则；否则只按精度目标停止，不按“显著了就停”。

## 7. 统计分析

统计单位为 lesson，而非单 turn：

1. 每位评审的 turn 分先在 lesson 内聚合；
2. 对同一 lesson 的系统差做 paired cluster bootstrap（10,000 次）；
3. 报告均值/中位数、差值、95% CI、效应量；
4. ordinal 分数可补充 cumulative-link mixed model，system 为固定效应，lesson 与 evaluator 为随机效应；
5. 次级维度使用 Holm 校正；
6. 自动指标与人评的相关性只作诊断。

## 8. 完备结论门

可以声称 G4 得到支持，需要：

- classroom appropriateness 主端点相对强基线有实际且稳定的改善；
- action–utterance consistency 不恶化；
- redundancy/violation 没有出现抵消主结论的严重退化；
- 知识交换至少有可信的自动证据或人工 substantive contribution 支持。

若只有 action-level G1/G2 改善、G4 人评无改善，则结论必须收缩为“策略层改进尚未可靠传递到语言实现”。不能用 BLEU、流畅个例或 LLM 自评替代。

## 9. 极小测试用例

- utterance 与前三条完全相同：exact repetition=1；
- 只有标点/大小写差异：规范化后仍应命中；
- 首个同角色 turn：冗余指标有效比较数为 0，记 NA；
- selected action 与 classifier label 相同的全样例：F1=1；
- unknown action 或缺失 state：硬失败并记录；
- 同步置换系统匿名 ID 不改变统计结果；
- 人评随机化表中同一输出不得重复或跨系统错配。

## 10. 产物

```text
artifacts/g4/
  automatic_turn_metrics.csv
  automatic_lesson_metrics.csv
  classifier_audit.csv
  knowledge_metrics.csv
  knowledge_extraction_audit.csv
  judgment_rubric.md
  blinded_items.jsonl
  randomization_manifest.csv
  ratings.csv
  agreement_and_bootstrap.json
```

所有文件记录 data hash、模型 revision、prompt、生成参数、seed、评审版本和代码 commit。
