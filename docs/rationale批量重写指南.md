# Rationale 批量重写指南

脚本 `scripts/data/rewrite_rationales.py` 使用 OpenAI 兼容接口重写训练数据中所有具有合法 `state`、`action` 和 `explanation` 的记录。原始 `data` 不会被覆盖；缺少 action 且本来就没有 rationale 的无标签 transition 会原样保留。

## 重写原则

- 模型只读取决策前的 state 和专家目标动作，不读取旧 rationale，也不读取 next_state。
- state 中最多保留最近 10 条发言、5 个历史动作，和训练侧窗口一致。
- rationale 必须引用 4 至 32 个字符的课堂原文，并解释当前证据、未解决需要和推进方向。
- Prompt 明确要求避免动作符号、动作类别名称、结构标签及“执行该动作是为了”等模板句。
- 5 种稳定分配的写作提示用于改变论述起点，但不改变决策语义。

Prompt 位于：

- `prompts/rationale_rewrite/system.txt`
- `prompts/rationale_rewrite/user.txt`
- `prompts/rationale_rewrite/retry.txt`

## 运行

先在 `.env` 或系统环境变量中配置：

```text
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://你的兼容接口/v1
RATIONALE_REWRITE_MODEL=gpt-5.5
```

只检查全部输入并查看两条实际 prompt，不调用 API：

```powershell
python -m scripts.data.rewrite_rationales --dry-run --dry-run-samples 2
```

正式重写：

```powershell
python -m scripts.data.rewrite_rationales --workers 8 --temperature 0.7
```

使用 `.env` 中的 DeepSeek 配置运行 20 条独立 smoke test：

```powershell
python -m scripts.data.rewrite_rationales --deepseek --smoke-test 20 --workers 4
```

该模式会优先分散动作类型和来源课堂，结果写入 `artifacts/rationale_rewrite_smoke/`，不会混入正式训练数据。

若服务支持 OpenAI JSON mode，可加 `--json-mode`；自定义兼容端不支持时不要添加。

指定正式训练 split：

```powershell
python -m scripts.data.rewrite_rationales `
  --input-dir artifacts/g1_formal/splits/train/data `
  --output-dir artifacts/g1_formal/rationale_rewrite/train/data `
  --workers 8
```

## 产物与恢复

默认输出：

- `artifacts/rationale_rewrite/data/`：替换 explanation 后的同构训练数据。
- `artifacts/rationale_rewrite/rewrite_audit.jsonl`：逐条保存原文、新文本、证据、重试次数和错误。
- `artifacts/rationale_rewrite/rewrite_manifest.json`：输入摘要、模型、prompt 版本和运行指纹。
- `artifacts/rationale_rewrite/rewrite_quality_report.json`：唯一率、长度、重试分布和高频开头。

每条成功结果都会立即追加到审计日志。请求中断后用完全相同的命令重跑即可续传。输入、prompt、模型、温度、seed 或接口地址发生变化时，脚本会拒绝复用旧结果；此时应指定新的 `--output-dir`。

生成后的程序校验仅检查 JSON 可解析以及 rationale 长度为 35 至 140 个字符。证据匹配、动作一致性、标签泄漏、套话和新旧相似度不触发自动重试，由 Prompt 自检和后续人工抽查负责。

建议先选择一个独立的小目录做 API smoke test，人工检查 20 至 50 条输出，再运行全部 9168 条有效 rationale。重写完成后，将 SFT 配置中的 `data_dir` 指向新数据目录，并重新训练所有依赖 rationale 的阶段。
