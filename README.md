# LA-IQL

LA-IQL（Language-Action Inverse Q-Learning）用于从离线课堂交互数据中学习带可读 rationale 的交互策略。项目包含 SFT、多阶段 checkpoint、LA-IQL 推理以及正式基线评测流程。

## 项目结构

```text
LA-IQL-Test/
├── iqlearning/       # 核心数据、动作、模型与日志模块
├── scripts/          # 按训练、推理、评测、维护和工作流分类的命令入口
├── baselines/        # 正式基线训练、推理、评测与审计脚本
├── prompts/          # 推理提示词与动作符号表
├── tests/            # 自动化契约测试
├── docs/             # 论文、训练指南与实验计划
├── data/             # 原始课堂数据
├── expert_data/      # 专家轨迹数据
├── artifacts/        # 当前实验的划分、报告与评测结果
├── checkpoints/      # 当前训练链路与正式基线模型
├── traj_rd/          # LA-IQL 推理轨迹
├── traj_baselines/   # 基线推理轨迹
├── logs/             # 运行日志
└── archive/          # 不再参与当前流程的历史文件（含恢复说明）
```

根目录只保留项目说明和环境配置；可执行入口统一放在 `scripts/`。历史文件不会删除，统一放入带日期的 `archive/` 快照。

## 当前训练链路

训练入口是 `scripts/training/sft.py`。切换阶段时只修改文件顶部的 `TRAINING_STAGE`：

```python
TRAINING_STAGE = 1  # 1、2、3 或 4
```

学习率、epoch、输入 checkpoint 和输出目录由 `STAGE_CONFIGS` 统一管理。当前有效链路为：

```text
checkpoints/sft_stage1/final
  -> checkpoints/sft_stage2/final
  -> checkpoints/sft_stage3_3/final
  -> checkpoints/sft_stage4_closure/final
```

运行训练：

```bash
python -m scripts.training.sft
```

`scripts/training/train_rationale_closure_stage4.py` 是 stage 4 的兼容入口。服务器训练和验收步骤见 [模型闭合改进与服务器训练指南](docs/模型闭合改进_服务器训练指南.md)。

## 主要入口

- `scripts/training/sft.py`：多阶段监督微调。
- `scripts/inference/inference_rd.py`：LA-IQL 推理并写入 `traj_rd/`。
- `scripts/evaluation/evaluate_g1.py`、`scripts/evaluation/evaluate_g2.py`：G1/G2 指标评测。
- `baselines/`：正式基线的完整运行与审计流程，详见 [基线说明](baselines/README.md)。
- `scripts/evaluation/validate_rationale_closure.py`：stage 4 rationale 闭合验收。

## SFT 输出契约

```text
<Rationale>解释文本</Rationale><Action>角色:符号</Action>
```

结束动作写为 `<Action>END</Action>`。Action 使用原始认知符号（如 `Pk`、`Ipk`、`An`），不使用中文释义。

每个 epoch 的增量快照保存在 `checkpoints/sft_stage*/epoch_NNN/`，完成后生成供推理直接加载的 dense `final/` checkpoint。

新版 SFT 针对自由生成退化增加了三层保护：

- PEFT 只训练四个新增结构 token 的 input embedding / LM head 行，不再全量更新巨大 LM head。
- 训练时把模型自己预测错的 rationale 或 Action token 写回前缀，再用原始标签监督恢复正确后缀。
- 每个 epoch 固定抽取 50 条验证样本做无强制补标签的贪心生成，并记录完整格式、短 pattern 重复退化、rationale 闭合及 Action 闭合率。

stage2/3 的 self-gen 比例分别为 20%/40%，且 policy 梯度可更新 LoRA 表征。验证 loss 始终固定使用 teacher rationale，避免随机 self-gen batch 数量导致不同 epoch 无法比较。

Stage 1–2 是论文所述的纯 MLE/联合 warm-up；Stage 3–4 在专家 transition 上加入 inverse soft-Q TD 正则：

```text
L_iql = (V(x_t) + log pi(a_t|x_t) - gamma V(x_{t+1}))^2
V(x) = logsumexp_a Q(x, a)
```

policy head 的 31 维输出直接参数化 `Q(x,a)`，`gamma=0.99`，TD 权重从 Stage 3 的 `0.05` 增至 Stage 4 的 `0.1`。当动作是 `END` 时，`V(x_{t+1})=0`；缺失下一条 rationale 标注的 transition 仍参与 SFT，但不参与 TD。

最终“结构合法且无重复退化”的自由生成率必须达到 95%，结果写入 `final/generation_validation.json`。未通过时训练以非零状态退出，下一 stage 也会拒绝加载。旧版 checkpoint 没有该报告且已经全量更新过 LM head，不能接入新版训练链；必须从 stage1 重新训练。

## 快速检查

```bash
python -m unittest discover -s tests -v
```

## 归档约定

归档目录按 `archive/YYYY-MM-DD-说明/` 命名。每个快照必须包含 `README.md`，说明归档原因、原路径以及恢复方式。当前代码不得依赖归档内路径。
