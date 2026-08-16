# G1 基线复现说明

本目录提供统一的 G1/RQ1 基线入口。所有正式实验必须使用
`artifacts/g1_formal/splits` 中预先冻结的 35/5/10 课例划分，不得用测试集调参。

baseline 的跨目标分类、完成状态、实现入口、轨迹和 checkpoint 统一登记在
[`catalog/baseline_catalog.json`](catalog/baseline_catalog.json)，人类可读索引见
[`catalog/README.md`](catalog/README.md)。新增或变更 baseline 后运行：

```powershell
python baselines/audit_baseline_catalog.py
```

本目录保留原有脚本位置，以维持冻结协议、结果 JSON 和复现命令中的路径兼容性。

G3 的 Matched SFT-Rationale 实现、训练与测评流程见
[`SFT_RATIONALE.md`](SFT_RATIONALE.md)。

## 已实现并完成 `G1-local@20` 实验的基线

- `sft_bc`：在专家 `(state, action)` 对上最小化 31 类交叉熵；不使用 rationale、TD 目标、IQ-Learn 损失或 Q 值重排。
- `direct_role_llm`：角色条件大模型直接联合选择角色、互动符号和话语。
- `uniform_random`：在允许的动作中均匀采样，用于检验多样性指标能否被无意义随机性刷高。
- `expert_frequency`：按训练集动作边际频率采样。
- `markov_1`：训练集一阶动作转移模型，使用强度为 5.0 的边际分布先验平滑。
- `heldout_expert_reference`：测试集专家序列的描述性参照，不参与显著性检验，也不作为可训练系统。

统计基线不需要 GPU：

```powershell
python baselines/statistical_baselines.py
```

它固定使用种子 42、43、44，最大 20 步，第 10 步前禁止 END。输出位于
`traj_baselines/formal`，训练统计保存在
`artifacts/g1_formal/statistical_baseline_model.json`。

## 冻结骨干的 SFT/BC

正式设置为 Qwen3.5-0.8B、3 epoch、batch size 4、学习率 `2e-5`、最大长度
512、种子 42/43/44：

```powershell
python baselines/g1_baselines.py train-bc `
  --data-dir artifacts/g1_formal/splits/train/data `
  --output-dir checkpoints/baselines/formal/sft_bc_seed42 `
  --model Qwen/Qwen3.5-0.8B --epochs 3 --batch-size 4 `
  --learning-rate 2e-5 --max-length 512 --training-mode frozen --seed 42
```

另两个种子只需同步修改 `--seed` 和输出目录。

## 8GB 显存 LoRA 策略基线

LoRA 策略训练已经在本机 8GB GPU 上通过 32 样本冒烟测试。该测试约 54 秒完成
32 个优化前向/反向批次；单样本资源探针记录峰值 allocated CUDA 显存为 1.581 GiB。
这些测试只证明流程可运行，不是论文结果。推荐正式参数如下：

```powershell
python baselines/g1_baselines.py train-bc `
  --data-dir artifacts/g1_formal/splits/train/data `
  --output-dir checkpoints/baselines/formal/lora_policy_seed42 `
  --model Qwen/Qwen3.5-0.8B --epochs 3 --batch-size 32 `
  --gradient-accumulation-steps 1 --gradient-checkpointing --learning-rate 1e-4 `
  --max-length 256 --training-mode lora --dtype bfloat16 `
  --lora-rank 8 --lora-alpha 16 --lora-dropout 0.05 --seed 42
```

batch 32 + checkpointing 的探针峰值 allocated 显存为 4.635 GiB；关闭 checkpointing
会在 8GB 上产生严重内存压力。单种子完整三轮预计约 1 小时，因此当前不把冒烟 checkpoint
纳入正式表格。正式实验应运行 42/43/44 三个种子，完成后使用与 `sft_bc` 相同的 rollout。

## 轨迹生成与公平性约束

BC/LoRA 分类器只选择动作，配置的大模型负责实现固定动作对应的课堂话语。正式 rollout
统一使用：`gpt-5.5`、temperature 0.8、最大 20 步、最早 END 第 10 步、文本窗口
30、动作窗口 5。不同方法不得分别针对测试集调整停止条件或解码参数。

所有轨迹均写入 `text`、`actions`、`turn_records`、`ended_by`、`steps` 和
`config` 等统一字段，供 `scripts/evaluation/evaluate_g1.py` 直接评测。

注意：按有效动作计，测试专家轨迹为 74–512 步，平均 198.8 步；上述 20 步结果只能用于短程诊断，
不能支撑整课或长程策略结论。教育领域、SCOPE-RL、EduChat、长度匹配和高显存参数见
`baselines/相关领域基线运行指南.md`。

## 两种 LM-likelihood rerank baseline

两种协议使用同一个平均 completion token log-likelihood 评分器，但回答不同问题。

### 1. 自由 rollout：动态候选池

`rollout-lm-rerank` 在每一步按该系统自己的当前上下文重新生成教师/学生候选，然后由本地 causal LM 选择平均 log-likelihood 最高的候选。被选话语写回历史，因此不同系统后续上下文和候选池可以自然分叉。

```powershell
python baselines/g1_baselines.py rollout-lm-rerank `
  --expert-dir artifacts/g1_formal/splits/test/expert_data `
  --data-dir artifacts/g1_formal/splits/test/data `
  --output-dir traj_baselines/formal_100/lm_likelihood_rerank/seed42 `
  --api-model deepseek-chat --api-key-env DEEPSEEK_API_KEY `
  --base-url $env:DEEPSEEK_BASE_URL --scorer-model Qwen/Qwen3.5-0.8B `
  --candidates-per-role 3 --temperature 0.8 `
  --max-steps 100 --min-end-step 50 --seed 42
```

该协议用于端到端轨迹比较。公平性控制对象是 lesson、初始状态、seed、候选数量、生成模型、温度、上下文窗口和停止预算，而不是后续逐步候选。

### 2. 固定 state：冻结共享候选池

该协议分成不可混合的两个阶段。第一阶段只运行一次候选生成器，并把每个 state、candidate pool 及其指纹保存下来：

```powershell
python baselines/g1_baselines.py freeze-lm-candidates `
  --state-dir artifacts/g1_formal/splits/test/data `
  --lesson-dir artifacts/g1_formal/splits/test/expert_data `
  --contract baselines/contracts/lm_likelihood_shared_pool_v1.json `
  --output-dir artifacts/g4_frozen_candidate_pools/seed42 `
  --api-model deepseek-chat --api-key-env DEEPSEEK_API_KEY `
  --base-url $env:DEEPSEEK_BASE_URL --candidates-per-role 3 `
  --temperature 0.8 --max-states-per-lesson 5 --seed 42
```

`--state-dir` 中每个 JSON 可以是含 `turn_records` 的轨迹对象，也可以是含 `state` 的转换样本列表。正式实验应在运行待比较模型之前，从 held-out 专家轨迹中预先冻结这些 states；不要按某一个待比较系统的自由 rollout 路径临时取样。

生成阶段硬性要求每个角色恰好 3 个候选，且同一角色内 symbol 和 utterance 均不重复；不满足时重试，耗尽重试后整课失败，不允许以较小候选池继续。

第二阶段不调用 API，也不重新生成候选。LM-likelihood 和 LA-IQL 分别读取同一 artifact：

```powershell
python baselines/g1_baselines.py rerank-lm-frozen `
  --candidate-pool-dir artifacts/g4_frozen_candidate_pools/seed42 `
  --output-dir traj_baselines/g4_fixed/lm_likelihood_rerank_frozen/seed42 `
  --scorer-model Qwen/Qwen3.5-0.8B --max-length 512 --seed 42
```

```powershell
python baselines/laiql_frozen_rerank.py `
  --candidate-pool-dir artifacts/g4_frozen_candidate_pools/seed42 `
  --checkpoint checkpoints/sft_stage3_3/final `
  --output-dir traj_rd/g4_fixed/la_iql_frozen/seed42 `
  --seed 42 --local-only
```

最后执行硬审计：

```powershell
python baselines/audit_shared_candidate_comparison.py `
  --candidate-pool-dir artifacts/g4_frozen_candidate_pools/seed42 `
  --lm-dir traj_baselines/g4_fixed/lm_likelihood_rerank_frozen/seed42 `
  --laiql-dir traj_rd/g4_fixed/la_iql_frozen/seed42 `
  --seed 42 --expected-lessons 10 --expected-states-per-lesson 5
```

审计同时比较 canonical state、canonical candidate pool、两类 hash 和选中项归属；任一不一致都会硬失败。两个输出 system id 分别是 `lm_likelihood_rerank_frozen` 和 `la_iql_frozen`，均兼容 `scripts/evaluation/evaluate_g4_v2.py`。

也可以使用统一工作流脚本一次运行正式三个 seed：

```powershell
.\baselines\run_lm_likelihood_baselines.ps1 -Mode all -Formal
```

统一脚本会静默读取仓库根目录 `.env` 中的 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL` 和可选的 `DEEPSEEK_MODEL`，不会打印密钥。可先只检查配置而不发起 API 请求：

```powershell
.\baselines\run_lm_likelihood_baselines.ps1 -Mode all -Preflight
```

`-Mode dynamic` 只运行自由 rollout；`-Mode freeze` 只生成共享候选池；`-Mode frozen` 会依次运行 LM 重排、LA-IQL 重排和共享池硬审计；`-Mode all` 运行全部阶段。`-Formal` 会禁止偏离冻结的 seeds、模型、候选数、state 数、温度和长度配置。

先运行隔离目录中的低成本闭环冒烟测试：

```powershell
.\baselines\run_lm_likelihood_baselines.ps1 -Mode all -Smoke -Seeds 42
```

`-Smoke` 自动限制为 1 lesson、2 个动态 turn、1 个固定 state，并使用独立的 smoke 输出目录，不会污染正式结果。通过后再运行 `-Mode all -Formal`。

三个 seed 的共享池审计全部通过后，准备 G4 盲评材料：

```powershell
python -m scripts.evaluation.evaluate_g4_v2 prepare `
  --target-system la_iql_frozen `
  --baseline-system lm_likelihood_rerank_frozen `
  --source la_iql_frozen@42=traj_rd/g4_fixed/la_iql_frozen/seed42 `
  --source la_iql_frozen@43=traj_rd/g4_fixed/la_iql_frozen/seed43 `
  --source la_iql_frozen@44=traj_rd/g4_fixed/la_iql_frozen/seed44 `
  --source lm_likelihood_rerank_frozen@42=traj_baselines/g4_fixed/lm_likelihood_rerank_frozen/seed42 `
  --source lm_likelihood_rerank_frozen@43=traj_baselines/g4_fixed/lm_likelihood_rerank_frozen/seed43 `
  --source lm_likelihood_rerank_frozen@44=traj_baselines/g4_fixed/lm_likelihood_rerank_frozen/seed44 `
  --min-shared-states 150 `
  --output-dir artifacts/g4_laiql_vs_lm_frozen
```
