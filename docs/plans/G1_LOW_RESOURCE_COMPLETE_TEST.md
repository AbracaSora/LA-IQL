# G1：交互模式多样性的低资源完备测试方法

## 1. 测试目标与边界

G1 检验生成的 interaction-act 序列是否具有丰富结构，并避免坍缩为短周期重复模式。它回答的是“是否多样”，不单独回答“是否正确或专家化”；因此所有结论必须与 G2 联合解释。

本方案的“完备”指同时覆盖：

1. 局部组合丰富度：Action Distinct-1/2/3；
2. 明确的退化行为：two-step cycle 与重复 motif；
3. 全局动作分布：经验熵；
4. 专家支持下的广度：expert-pattern coverage@20；
5. 结果是否只由少数 lesson 驱动：跨轨迹方差与 lesson-level 分布。

不测教育效果，不把高熵或高 Distinct 单独解释为质量提升。

## 2. 最省资源的总体设计

### 2.1 数据复用

不额外调用模型。直接复用 G2–G4 正式实验中保存的同一批生成轨迹：

```text
lesson_id, system_id, model_seed, generation_seed,
turn_id, role, selected_action, utterance
```

专家轨迹只需预计算一次。所有系统必须使用相同 held-out lessons、终止规则、最大轮数和预声明 seeds。若轨迹长度不同，主分析采用 macro-by-lesson，避免长轨迹支配结果；同时报告 pooled 描述值。

### 2.2 分级执行

- L0 单元测试：手工序列，无 GPU/API 成本。
- L1 smoke：每系统 2 个 lesson、1 个 seed，检查流水线。
- L2 单种子判定：全部 held-out lessons，快速发现退化系统。
- L3 正式测试：仅保留的核心系统，至少 3 个固定 seed。

L2 不能替代 L3 的正式主张，但可避免把资源浪费在明显失效的配置上。

## 3. 指标定义

令 lesson \(l\) 的动作序列为 \(A_l=(a_1,\ldots,a_T)\)，其连续 \(n\)-gram 多重集为 \(N_n(A_l)\)。

### 3.1 Action Distinct-n

\[
D_n(A_l)=\frac{|\operatorname{unique}(N_n(A_l))|}{|N_n(A_l)|},\quad n\in\{1,2,3\}.
\]

方向为越高越多样。主报告 \(D_2\)，\(D_1,D_3\) 为诊断项。若 \(T<n\)，该 lesson 记为缺失，不记为 0；汇报有效 lesson 数。

### 3.2 Two-step cycle rate

对所有可形成四元窗口的位置，判断 \(a_t=a_{t+2}\)、\(a_{t+1}=a_{t+3}\) 且 \(a_t\ne a_{t+1}\)：

\[
C_2(A_l)=\frac{\sum_{t=1}^{T-3}\mathbb{1}[a_t=a_{t+2}\land
a_{t+1}=a_{t+3}\land a_t\ne a_{t+1}]}{\max(T-3,0)}.
\]

越低越好。排除 `AAAA`，因为它由重复 motif 单独捕获。\(T<4\) 时记缺失。

### 3.3 重复 local motif rate

冻结以下互斥或可审计的退化模板：

- `AAA`：连续三次同动作；
- `ABAB`：两动作周期；
- `ABCABC`：三动作周期，且 A、B、C 不全相同。

主实现按“被至少一个退化窗口覆盖的动作位置数 / 总动作数”计算，避免重叠窗口重复计数。越低越好。另保存各模板计数。

### 3.4 经验动作熵

\[
H_l=-\sum_{a\in\mathcal A}p_l(a)\log p_l(a).
\]

主报告归一化熵 \(H_l/\log 31\)，范围 \([0,1]\)；附录可报告自然对数原值。零频动作按 \(0\log0=0\) 处理，不做平滑。高熵不能独立证明更优。

### 3.5 Expert-pattern coverage@20

仅用训练专家集挖掘动作 2/3-gram，按支持 lesson 数排序，确定前 20 个模式集合 \(P_{20}\)。对系统生成集合：

\[
\operatorname{Cov@20}
=\frac{|\{p\in P_{20}:p\text{ 至少出现于一个生成 lesson}\}|}{20}.
\]

为防止样本量大者天然占优，正式比较采用固定 lesson 数，并增加 bootstrap 中等量重采样。训练专家集固定后缓存 \(P_{20}\)，严禁读取 test 专家动作来定义模式。

### 3.6 跨轨迹方差

报告 lesson-level \(D_2\) 的方差、IQR 与分布图。方差不是“越高越好”；其用途是识别平均多样性是否由极少数异常 lesson 造成。

## 4. 计算算法

```text
ALGORITHM EvaluateG1(trajectories, expert_train, action_space):
    REQUIRE action_space is the frozen 31-label set
    REQUIRE trajectories are grouped by system, seed, lesson

    P20 <- top_20_patterns_by_lesson_support(expert_train, n in {2, 3})

    FOR each (system, seed):
        rows <- []
        generated_pattern_set <- empty set

        FOR each lesson sequence A:
            validate_labels_and_order(A, action_space)
            d1 <- distinct(A, 1) if len(A) >= 1 else NA
            d2 <- distinct(A, 2) if len(A) >= 2 else NA
            d3 <- distinct(A, 3) if len(A) >= 3 else NA
            cycle2 <- ABAB_window_rate(A) if len(A) >= 4 else NA
            motif <- covered_position_rate(A, ["AAA", "ABAB", "ABCABC"])
            entropy <- normalized_empirical_entropy(A, 31)
            generated_pattern_set <- generated_pattern_set UNION ngrams(A, 2, 3)
            append lesson metrics to rows

        coverage20 <- size(P20 INTERSECT generated_pattern_set) / 20
        save rows and macro means
        save variance and IQR of lesson-level d2

    RETURN lesson table, aggregate table, cached P20
```

复杂度为 \(O(N)\)，其中 \(N\) 是总动作数；内存可通过流式计数控制为 \(O(31^3)\) 以下。

## 5. 统计与比较

统计单位固定为 lesson。对系统 A 与 B：

1. 在相同 lesson、相同 seed 上计算差值；
2. 以 lesson 为簇做 paired bootstrap，建议 10,000 次、固定 bootstrap seed；
3. 报告均值差、95% CI、配对标准化效应量；
4. G1 指标为同一族，使用 Holm 校正；
5. coverage@20 在每个 bootstrap 样本中重新计算，不能把单个全局值当作独立 lesson 观测。

先看效应方向和 CI，再看显著性。不得挑选最佳 seed；正式表报告预声明 seeds 的均值、标准差及合并 lesson-level 区间。

## 6. 最小测试样例

| 序列 | 预期 Distinct-2 | 预期 Cycle-2 | 预期现象 |
|---|---:|---:|---|
| `A A A A` | \(1/3\) | 0 | `AAA` motif 高，熵为 0 |
| `A B A B` | \(2/3\) | 1 | 完整 two-step cycle |
| `A B C D` | 1 | 0 | 局部无重复 |
| `A` | NA | NA | D1=1，其余按短序列规则处理 |

另做属性测试：

- 重命名动作标签不改变任何 G1 值；
- 重复拼接 `ABAB` 不应降低 cycle rate；
- 输入顺序被打乱时必须触发 turn 顺序验证；
- 含未知标签时失败并记录，不得静默映射。

## 7. 完备性与节省资源的判定门

G1 测试完成必须同时满足：

- 主指标 D2、Cycle-2、熵、Cov@20 均有 lesson-level 或可重采样输出；
- D1/D3、motif、跨轨迹离散度可用于诊断；
- 专家模式仅由 train 定义；
- 系统比较共享 lessons、长度规则与 seeds；
- 结论与 G2 联合陈述。

低资源停止规则：若 L2 中系统同时表现为 D2 不高于 SFT/BC、Cycle-2 更高、Cov@20 更低，则停止该配置的额外生成，只保留失败记录；核心预声明系统仍须完成 L3。

## 8. 产物

```text
artifacts/g1/
  metric_config.json
  expert_patterns_top20.json
  lesson_metrics.csv
  aggregate_metrics.json
  paired_bootstrap.csv
  unit_test_report.txt
```

每个文件记录 data hash、commit、系统、seed、指标版本和生成配置。
