# G3：Rationale–Action 一致性的低资源完备测试方法

## 1. 测试目标与证据层次

G3 检验动作前生成的 rationale 是否与最终动作一致。仅证明“从 rationale 能猜到 action”仍可能是标签泄漏或事后合理化，因此完备测试必须依次排除：

1. 显式/模板化标签泄漏；
2. rationale 只是复述状态、没有增量信息；
3. predictor 只学到类别先验；
4. rationale 与 action 相关但对策略没有干预效应；
5. 文本可预测但人类不认为它真正支持动作。

主自动指标为 incremental simulatability：

\[
\Delta_{sim}=F_1^{macro}(s,z\rightarrow a)-F_1^{macro}(s\rightarrow a).
\]

主判断端点为盲审 action support（1–5）。

## 2. 资源最小化策略

- 复用正式生成日志中的 state、rationale、action、31 类概率，不重新生成轨迹。
- 三种 predictor 共享同一轻量 encoder 的冻结表示，只训练线性头；只有线性头不足时才升级到小型 encoder fine-tuning。
- 一次训练可得到 state-only、rationale-only、state+rationale 三路结果。
- paraphrase 先采用确定性轻规则/回译缓存；只有无法保持语义时才调用一次 LLM 并永久缓存。
- counterfactual 每样本只选择一个“同角色、policy 次高概率”的替代动作，避免遍历 31 类。
- 人评只比较 LA-IQL、SFT/BC（若有 rationale）及 w/o consistency；优先配对、分层抽样。

predictor 的训练 lesson 与被评系统的 G3 evaluation lessons 必须完全不相交。

## 3. 泄漏过滤与审计

### 3.1 Mask 范围

对 rationale 中以下内容做大小写无关、Unicode 规范化后的最长匹配替换：

- 31 个 action symbols；
- canonical names；
- 缩写、连字符/空格变体；
- schema 固定串（如 `<Action>` 后内容）；
- 能确定性映射到唯一动作的模板短语。

替换为统一 `[MASK_ACTION]`，不得用不同 mask 暗示不同类别。记录：

- raw leakage rate：含至少一个泄漏串的样本比例；
- token leakage density；
- mask 后为空或只剩停用语的比例；
- 各系统、各 action 的泄漏率。

词表只由训练 schema 与开发集审计冻结，不看 test label-rationale 共现来扩充。

### 3.2 Mask 后双版本

主分析用 masked rationale；raw rationale 结果仅作为泄漏诊断。若 raw 高、masked 接近多数基线，必须报告解释信号主要来自泄漏。

## 4. 独立 predictor 设计

### 4.1 输入与输出

- `S`：仅 state；
- `R`：仅 masked rationale；
- `S+R`：二者拼接并用 segment marker 分隔；
- 输出：固定 31 类。

首选廉价实现：冻结一个本地已有 sentence encoder，分别编码 S、R，拼接 embedding 后训练带 class weights 的 multinomial logistic regression。模型、正则系数、早停规则只在 predictor validation lessons 上选。

若本地没有合适 encoder，可用 TF-IDF 1–2 gram + logistic regression 作为预注册最低成本主实现，并把小型 transformer 作为敏感性分析。

### 4.2 指标

- masked R-only Macro-F1；
- S-only Macro-F1；
- S+R Macro-F1；
- \(\Delta_{sim}\)；
- per-class F1、confusion matrix；
- 31 类固定 label set，零支持类 F1=0，并另报 supported-class F1。

目标 action 是被评系统实际选中的 action，而不是专家 action。

## 5. 控制实验

### 5.1 Majority control

始终预测 predictor-train 中最常见 action，报告 Accuracy 与 Macro-F1。所有模型必须明显超过该基线才具有信息性。

### 5.2 Shuffled-rationale control

在相同 lesson 分层内、同角色内置换 rationale，保持长度和风格近似但破坏样本配对。至少 20 个固定 shuffle seeds，报告：

\[
\Delta_{shuffle}=F_1(S+R_{shuffle})-F_1(S).
\]

有效 rationale 应使真实 \(\Delta_{sim}\) 高于 shuffle 分布的 95% 区间。

### 5.3 Label-prior control

报告只用 role、turn index bucket、rationale length 的轻量分类器，确认增益不是格式或位置线索。

## 6. 忠实性干预

对同一 state 创建三种 rationale：

1. Remove：删除 rationale；
2. Paraphrase：保持含义、改变表面形式；
3. Counterfactual：替换为支持一个同角色替代动作 \(a'\) 的 rationale。

记录原动作概率 \(p(a)\)、完整策略分布和 counterfactual 目标概率 \(p(a')\)：

- 删除效应：\(p_{orig}(a)-p_{remove}(a)\)；
- paraphrase stability：\(1-\operatorname{JSD}(\pi_{orig},\pi_{para})\)；
- counterfactual lift：\(p_{cf}(a')-p_{orig}(a')\)；
- flip rate：counterfactual 后 argmax 是否变成 \(a'\)；
- 分布变化：\(\operatorname{JSD}(\pi_{orig},\pi_{cf})\)。

如果体系在推理时根本不把 rationale 输入动作决策，则 counterfactual 不能证明因果忠实；此时 G3 结论必须收缩为“可读的一致性/可模拟性”。

## 7. 核心伪代码

```text
ALGORITHM MaskRationale(text, frozen_lexicon):
    text <- unicode_normalize_and_casefold(text)
    matches <- longest_nonoverlapping_matches(text, frozen_lexicon)
    RETURN replace_all(matches, "[MASK_ACTION]"), audit_record(matches)

ALGORITHM EvaluateSimulatability(records, predictor_split):
    REQUIRE no lesson overlap between predictor train/valid/test
    FOR each record:
        masked_r <- MaskRationale(record.rationale)
        Xs <- encode(record.state)
        Xr <- encode(masked_r)

    fit M_s on Xs -> selected_action
    fit M_r on Xr -> selected_action
    fit M_sr on concat(Xs, Xr) -> selected_action

    f_s <- MacroF1_31(M_s)
    f_r <- MacroF1_31(M_r)
    f_sr <- MacroF1_31(M_sr)
    delta_sim <- f_sr - f_s

    FOR shuffle_seed in fixed_20_seeds:
        r_shuf <- permute_within_role_and_lesson(masked_r)
        fit identical M_sr_shuf
        save MacroF1_31(M_sr_shuf) - f_s

    RETURN scores, per-class results, leakage audit, shuffle distribution

ALGORITHM EvaluateInterventions(policy, sampled_records):
    FOR each record:
        a_prime <- highest_probability_same_role_action_except_selected(record)
        r_remove <- empty rationale
        r_para <- cached_semantic_paraphrase(record.rationale)
        r_cf <- cached_rationale_supporting(a_prime)
        pi_orig, pi_remove, pi_para, pi_cf <- policy distributions
        compute deletion effect, paraphrase stability,
                counterfactual lift, flip, and JSD
    RETURN paired lesson-level table
```

## 8. 最小盲审

### 8.1 评分材料

向评审提供匿名化 state、masked rationale 和 selected action，不给系统名。主问题：

> 该 rationale 是否具体且充分地支持在当前课堂状态下选择此 action？

1–5 锚点：

- 1：矛盾、无关或明显支持另一动作；
- 2：仅有极弱/泛泛关联；
- 3：部分支持，但关键连接缺失；
- 4：清楚支持，只有轻微缺口；
- 5：具体、充分且无矛盾地支持该动作。

次级评分：relevance、specificity、usefulness、readability；不得事后替换主端点。

### 8.2 省资源抽样

先做 10–20 项 pilot，只修 rubric，不进入结果。正式样本以 lesson 为簇、按 action 频率分层，核心是 LA-IQL 对最强 rationale baseline 的配对比较。样本量应由 pilot 的配对差方差和目标 CI 宽度决定；资源不足时减少系统数，不减少主比较的盲法和重复标注。

每项至少 2 名评审；抽取至少 20% 三重标注用于 agreement。报告 Krippendorff's alpha/加权 kappa、评审背景、排除、报酬与 CI。

## 9. 统计、判据与单元测试

以 lesson 为统计单位，对 \(\Delta_{sim}\)、干预量和人评分做 paired cluster bootstrap 10,000 次。多个次级指标用 Holm 校正。

支持强 G3 主张需同时满足：

- mask 后 \(\Delta_{sim}>0\)，且高于 shuffled control；
- predictor 显著优于 majority/format controls；
- paraphrase 基本稳定；
- counterfactual 对目标动作有方向正确的 lift；
- action-support 盲审优于强基线。

极小测试：

- rationale 只含 action name：mask 后不得仍可恢复该词；
- 同一 rationale 打乱配对后，确定性测试数据上的增益应消失；
- identical original/paraphrase 分布的 JSD=0；
- counterfactual 目标动作不能等于原动作；
- lesson split 有任何交集时程序必须失败。

## 10. 输出

```text
artifacts/g3/
  leakage_lexicon.json
  leakage_audit.csv
  predictor_split.json
  predictor_scores.json
  confusion_matrices/
  shuffle_controls.csv
  interventions.csv
  blinded_judgment_items.jsonl
  judgment_results.csv
```
