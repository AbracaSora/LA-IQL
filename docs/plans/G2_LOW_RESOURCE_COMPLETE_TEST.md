# G2：专家模式对齐的低资源完备测试方法

## 1. 测试目标

G2 检验生成动作模式的分布是否逼近 held-out 专家轨迹。由于一个课堂状态可能有多种合理下一动作，不能只用逐点 Accuracy，也不能把单条专家轨迹当作唯一正确路径。

完备证据包含四个互补层次：

1. 局部决策：held-out next-action Macro-F1；
2. 模式分布：action-pattern Jensen–Shannon divergence（主自动端点）；
3. 动态结构：transition-matrix distance；
4. 支撑集约束：generated n-gram expert support。

## 2. 最低资源设计

- 与 G1 复用完全相同的动作轨迹，不新增生成。
- 专家 n-gram、频数和转移计数预计算并缓存一次。
- F1 直接评估已有 policy checkpoint，不生成自然语言、不调用 role LLM。
- 首先跑单 seed 全 held-out lessons；只有核心比较进入至少 3 个预声明 seeds。
- 所有 reranker 复用逐状态完全相同的候选集合，可从缓存重新打分。

严禁为了某系统改变动作标签集、平滑、候选数或 test 子集。

## 3. 主端点：action-pattern JS divergence

### 3.1 模式定义

主分析使用动作 bigram 分布；trigram 为敏感性分析。对每个 lesson 分别计算专家与系统的模式分布，若同一 lesson 只有一条参考，则同时报告：

- paired lesson JS：用于配对不确定性；
- pooled corpus JS：用于稳定的总体描述。

令 \(P,Q\) 是相同词表上的分布，\(M=(P+Q)/2\)：

\[
\operatorname{JSD}(P,Q)=\frac12D_{KL}(P\|M)+\frac12D_{KL}(Q\|M).
\]

使用 \(\log_2\)，范围 \([0,1]\)，越低越好。

### 3.2 平滑与词表

词表固定为专家训练集与所有 31×31 理论 bigram 的交集策略之一，必须预先冻结。推荐直接使用全部 \(31^2\) bigram，并对两个分布都加相同的 Jeffreys 平滑 \(\alpha=0.5\)，避免零频不稳定。敏感性分析使用 \(\alpha\in\{0,0.1,1\}\)；\(\alpha=0\) 时按 JSD 的零项极限实现。

不得用 test 输出挑选 \(\alpha\)。

## 4. 次级指标

### 4.1 Held-out next-action Macro-F1

对每个专家状态 \(s_t\)，policy 在固定 31 类上输出 \(\hat a_t\)。Macro-F1 始终以全部 31 类为 label set：

\[
F_1^{macro}=\frac1{31}\sum_{c=1}^{31}F_{1,c}.
\]

某类在真值和预测中均无样本时该类 F1 记 0，并同时报告 test 支持数与 supported-class Macro-F1，防止指标被零支持类掩盖。主表使用固定 31 类版本。

### 4.2 Transition-matrix distance

构建行归一化转移矩阵 \(T_{ij}=P(a_{t+1}=j\mid a_t=i)\)。每行加 \(\alpha=0.5\)；对专家中有出边的行，按专家行频率加权计算：

\[
D_T=\sum_i w_i\cdot \operatorname{JSD}(T_i^{expert},T_i^{model}).
\]

越低越好。另报告非加权均值，诊断稀有动作。

### 4.3 Expert support of generated n-grams

从专家训练集构造支持集合 \(S_n\)。对生成 n-gram token 按出现次数计算：

\[
\operatorname{Support}_n=
\frac{\sum_{g\in N_n^{gen}}\mathbb 1[g\in S_n]}
{|N_n^{gen}|},\quad n\in\{2,3\}.
\]

主报告 bigram support，trigram 为严格诊断。越高表示越少 OOD 模式，但过高可能是复制，必须结合 G1。

## 5. 算法伪代码

```text
ALGORITHM FitExpertReference(expert_train, action_space, alpha):
    vocab2 <- all ordered pairs from action_space
    vocab3 <- all observed train trigrams
    support2 <- observed train bigrams
    support3 <- observed train trigrams
    transition_counts <- count adjacent actions in expert_train
    RETURN frozen reference object with hashes

ALGORITHM EvaluateG2(policy, generated, expert_eval, reference):
    # Local decision, no language generation
    FOR each expert state-target pair (s, y):
        probs <- policy.predict_31(s)
        pred <- deterministic_argmax(probs)
        store lesson_id, y, pred, probs
    f1_31 <- macro_f1(y, pred, labels=all_31, zero_division=0)

    FOR each paired lesson:
        P <- smoothed_bigram_distribution(expert_lesson, alpha=0.5)
        Q <- smoothed_bigram_distribution(generated_lesson, alpha=0.5)
        js_lesson <- JSD_base2(P, Q)
        store js_lesson

    pooled_js <- JSD_base2(
        smoothed_bigram_distribution(all expert eval actions),
        smoothed_bigram_distribution(all generated actions))

    DT <- weighted_row_JSD(
        transition_matrix(expert_eval),
        transition_matrix(generated))

    support2 <- fraction_of_generated_ngrams_in_train_support(generated, 2)
    support3 <- fraction_of_generated_ngrams_in_train_support(generated, 3)

    RETURN per-example predictions, per-lesson metrics, aggregates
```

时间复杂度为 \(O(N+31^2)\)，不需要 GPU（F1 的 policy forward 除外）；参考对象一旦缓存，所有系统共享。

## 6. 公平比较与统计

主比较为 LA-IQL 对 SFT/BC，并预声明 direct generation 为第二比较。统计单位为 lesson：

- 对 lesson JS 做 paired bootstrap 10,000 次，95% CI；
- 对 Macro-F1 用 lesson cluster bootstrap：重采样 lesson 后汇总其中全部 turns；
- transition distance 与 support 在每次重采样中从计数重新计算；
- 报告差值（LA-IQL − baseline），JSD/距离负值为改善，F1/support 正值为改善；
- 多系统对主端点的比较用 Holm 校正；
- 至少 3 个固定模型 seed，不选择最佳 seed。

建议预声明“实质改善阈值”而不是只依赖 \(p\) 值。例如用开发集和测量分辨率设定最小有意义 JSD 差值；不能在看 test 后确定。

## 7. 最小正确性测试

1. \(P=Q\) 时 JSD=0。
2. \(P=(1,0),Q=(0,1)\)，base-2 JSD=1。
3. 生成 bigram 全在专家集合时 support=1；全不在时为 0。
4. 两个相同转移矩阵距离为 0。
5. 将动作 ID 同步置换后所有分布距离不变。
6. Macro-F1 必须输出 31 类定义；构造只有一类出现的样例，确认其余类按 0 计。
7. 空序列、单动作序列对 bigram 指标记 NA，并报告有效 lesson 数。

## 8. 结论判据与失败解释

支持 G2 的最低证据是：主端点 JSD 相对强 SFT/BC 有方向一致、具有实际量级且 CI 不跨预声明无效区间的改善；同时 transition distance、support 与 Macro-F1 不出现严重反向证据。

以下情况不能声称“更专家化”：

- 仅 Macro-F1 上升而模式 JSD 变差；
- support 很高但 G1 显示严重复制/坍缩；
- pooled JS 改善但多数 lesson 变差；
- 只在一个 seed 或挑选后的子集成立。

低资源停止门：单 seed L2 若主端点明显劣于 SFT/BC且实现审计无误，停止非核心变体的多 seed 扩展；保留 Full 与预声明强基线完成正式比较。

## 9. 输出产物

```text
artifacts/g2/
  expert_reference.json
  next_action_predictions.parquet
  lesson_metrics.csv
  aggregate_metrics.json
  bootstrap_results.csv
  smoothing_sensitivity.csv
  unit_test_report.txt
```

所有产物写入数据版本、split、checkpoint revision、候选缓存 hash、seed 和代码 commit。
