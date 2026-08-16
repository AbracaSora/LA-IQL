# 脚本入口

所有命令都应在项目根目录运行。Python 脚本采用模块方式启动，以保证包导入和相对数据路径一致。

| 分类 | 主要入口 | 示例 |
|---|---|---|
| 训练 | `training/sft.py` | `python -m scripts.training.sft` |
| 推理 | `inference/inference_rd.py` | `python -m scripts.inference.inference_rd` |
| 评测 | `evaluation/evaluate_g1.py` | `python -m scripts.evaluation.evaluate_g1 --help` |
| 验证 | `evaluation/validate_rationale_closure.py` | `python -m scripts.evaluation.validate_rationale_closure` |
| 维护 | `maintenance/recover_epoch_checkpoint.py` | `python -m scripts.maintenance.recover_epoch_checkpoint` |
| 工作流 | `workflows/*.ps1` | `powershell -File scripts/workflows/run_laiql_stage3_3_until_complete.ps1` |

`training/`、`inference/`、`evaluation/` 和 `maintenance/` 都是 Python 包。其他代码需要复用其中实现时，应使用完整包名导入，例如 `from scripts.inference import inference_rd`。
