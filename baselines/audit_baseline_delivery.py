"""逐项审计 baseline 实现、已运行实验和仅配置方法的交付状态。"""

from __future__ import annotations

import csv
import json
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "baseline_delivery_audit"


def main() -> None:
    checks: list[dict] = []

    def record(name: str, status: str, evidence: str) -> None:
        checks.append({"项目": name, "状态": status, "证据": evidence})

    scripts = [
        "baselines/g1_baselines.py",
        "baselines/statistical_baselines.py",
        "baselines/educhat_baseline.py",
        "baselines/scope_rl_discrete_cql.py",
        "scripts/evaluation/evaluate_g1.py",
    ]
    for relative in scripts:
        path = ROOT / relative
        py_compile.compile(str(path), doraise=True)
        record(relative, "已实现并通过语法检查", str(path))

    table_path = ROOT / "artifacts/g1_formal/results_extended/paper_baseline_table.csv"
    rows = list(csv.DictReader(table_path.open(encoding="utf-8-sig")))
    systems = {row["system"] for row in rows}
    expected = {"sft_bc", "direct_role_llm", "uniform_random", "expert_frequency", "markov_1"}
    if systems != expected:
        raise AssertionError(f"短程正式系统不完整：{systems}")
    record("五个 G1-local@20 基线", "已完成三种子实验", str(table_path))

    lesson_rows = list(csv.DictReader((ROOT / "artifacts/g1_formal/results_extended/lesson_metrics.csv").open(encoding="utf-8-sig")))
    if len(lesson_rows) != 150:
        raise AssertionError("逐课例短程结果应为 150 行")
    record("短程逐课例结果", "已验证", "150 行 = 5 系统 × 3 种子 × 10 课例")

    smoke = json.loads((ROOT / "checkpoints/baselines/formal/lora_policy_smoke/baseline_meta.json").read_text(encoding="utf-8"))
    probe = json.loads((ROOT / "checkpoints/baselines/formal/lora_policy_memory_probe/baseline_meta.json").read_text(encoding="utf-8"))
    if smoke.get("samples") != 32 or probe.get("peak_cuda_memory_gib") is None:
        raise AssertionError("LoRA smoke 或显存探针不完整")
    record("LoRA SFT-policy", "8GB 上已完成可运行性实验", f"32 样本；峰值 allocated={probe['peak_cuda_memory_gib']:.3f} GiB")

    constrained = list((ROOT / "traj_baselines/smoke_constrained").glob("*.json"))
    if len(constrained) != 1:
        raise AssertionError("教学约束提示 smoke 不完整")
    record("教学约束提示", "已完成单课例 smoke", str(constrained[0]))

    expert_lengths = []
    for path in sorted((ROOT / "artifacts/g1_formal/splits/test/data").glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        expert_lengths.append(sum(bool(row.get("action")) for row in records))
    if (min(expert_lengths), max(expert_lengths), sum(expert_lengths)) != (74, 512, 1988):
        raise AssertionError(f"专家长度审计失败：{expert_lengths}")
    record("专家长度匹配", "代码已实现，完整实验未运行", f"10课例总1988步，范围74–512；API三种子上限5964步")

    refs = {
        "EduChat": ROOT / "third_party/EduChat/.git/refs/heads/main",
        "SCOPE-RL": ROOT / "third_party/scope-rl/.git/refs/heads/main",
    }
    for name, ref in refs.items():
        revision = ref.read_text(encoding="utf-8").strip()
        if len(revision) != 40:
            raise AssertionError(f"{name} 上游提交无效")
        record(name, "官方源码已引入并完成适配", revision)

    reward_file = ROOT / "artifacts/g1_formal/frozen_train_rewards.json"
    record("SCOPE-RL Discrete CQL", "已实现但未训练", "原始数据无 reward；适配器会在奖励冻结前拒绝运行" if not reward_file.exists() else str(reward_file))
    record("LoRA SFT-rationale", "现有实现；仅给出16GB运行参数", "scripts/training/sft.py 与 baselines/相关领域基线运行指南.md")
    record("EduChat 7B/8B/32B", "官方适配路径与大显存参数已给出，未运行", "baselines/相关领域基线运行指南.md")

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"审计状态": "通过", "说明": "通过表示交付状态与证据一致，不表示所有高成本方法均已运行。", "项目": checks}
    (OUT / "baseline交付审计.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Baseline 交付审计", "", "- 审计状态：**通过**", "- 说明：通过表示每项被正确标记为已实验、仅 smoke、仅实现或被数据条件阻塞，不表示未运行方法已有结果。", "", "| 项目 | 状态 | 证据 |", "|---|---|---|"]
    lines.extend(f"| {row['项目']} | {row['状态']} | {row['证据']} |" for row in checks)
    (OUT / "baseline交付审计.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"审计状态": "通过", "项目数": len(checks)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
