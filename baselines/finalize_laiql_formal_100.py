"""校验 LA-IQL G1@100 轨迹并生成统一指标与中文结果记录。"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
TRAJ_ROOT = ROOT / "traj_rd" / "formal_100" / "la_iql"
RESULT_ROOT = ROOT / "artifacts" / "g1_formal_100" / "laiql_results"
SEEDS = (42, 43, 44)
LESSONS = 10


def validate() -> None:
    errors: list[str] = []
    for seed in SEEDS:
        directory = TRAJ_ROOT / f"seed{seed}"
        paths = sorted(directory.glob("*.json"))
        if len(paths) != LESSONS:
            errors.append(f"seed {seed}: {len(paths)}/{LESSONS} 条完整轨迹")
            continue
        for path in paths:
            value = json.loads(path.read_text(encoding="utf-8"))
            config = value.get("config", {})
            checks = {
                "system_id": value.get("system_id") == "la_iql",
                "generation_seed": value.get("generation_seed") == seed,
                "checkpoint": config.get("checkpoint") == "checkpoints\\sft_stage3_3\\final",
                "max_steps": config.get("max_steps") == 100,
                "end_min_step": config.get("end_min_step") == 50,
                "generation_mode": config.get("generation_mode") == "candidate_rerank",
                "candidates_per_role": config.get("candidates_per_role") == 3,
                "role_text_window": config.get("role_text_window") == 30,
                "role_action_window": config.get("role_action_window") == 5,
                "policy_text_window": config.get("policy_text_window") == 2,
                "policy_action_window": config.get("policy_action_window") == 2,
                "complete": value.get("ended_by") in {"END", "max_steps"},
            }
            errors.extend(f"{path}: {name} 不符合协议" for name, ok in checks.items() if not ok)
    if errors:
        raise RuntimeError("LA-IQL G1@100 完成审计失败：\n" + "\n".join(errors))


def evaluate() -> None:
    sources: list[str] = []
    for seed in SEEDS:
        sources.extend(["--source", f"la_iql@{seed}={TRAJ_ROOT / f'seed{seed}'}"])
    subprocess.run(
        [
            str(PYTHON),
            "-m",
            "scripts.evaluation.evaluate_g1",
            "--expert-train-dir",
            str(ROOT / "artifacts/g1_formal/splits/train/data"),
            "--output-dir",
            str(RESULT_ROOT),
            "--bootstrap-samples",
            "10000",
            *sources,
        ],
        cwd=ROOT,
        check=True,
    )


def write_chinese_record() -> None:
    table_path = RESULT_ROOT / "paper_baseline_table.csv"
    with table_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1 or rows[0]["system"] != "la_iql":
        raise RuntimeError("LA-IQL 汇总表内容异常")
    row = rows[0]
    metrics = (
        ("Distinct-1", "distinct_1"),
        ("Distinct-2", "distinct_2"),
        ("Distinct-3", "distinct_3"),
        ("Cycle-2", "cycle2_rate"),
        ("Motif", "motif_rate"),
        ("归一化熵", "entropy_normalized"),
        ("Cov.@20", "expert_pattern_coverage_at_20"),
    )
    cells = [
        f"{float(row[f'{key}_mean']):.4f} ± {float(row[f'{key}_std']):.4f}"
        for _, key in metrics
    ]
    markdown = [
        "# LA-IQL G1@100 实验结果",
        "",
        "- Checkpoint：`checkpoints/sft_stage3_3/final`",
        "- 测试规模：3 个随机种子 × 10 个冻结测试课例",
        "- 随机种子：42、43、44",
        "- 轨迹长度：最多 100 步；第 50 步前禁止 `END`",
        "- 生成方式：教师与学生各生成 3 个候选，由 LA-IQL policy 进行 Q 值重排",
        "- 聚合方式：每个种子内按课例宏平均，再报告三个种子的均值与总体标准差",
        "",
        "| Method | " + " | ".join(label for label, _ in metrics) + " |",
        "|---|" + "---:|" * len(metrics),
        "| LA-IQL | " + " | ".join(cells) + " |",
        "",
        "数据文件：",
        "",
        "- `artifacts/g1_formal_100/laiql_results/paper_baseline_table.csv`",
        "- `artifacts/g1_formal_100/laiql_results/lesson_metrics.csv`",
        "- `artifacts/g1_formal_100/laiql_results/aggregate_metrics.json`",
        "- `artifacts/g1_formal_100/laiql_results/metric_config.json`",
        "- `artifacts/g1_formal_100/laiql_results/unit_test_report.txt`",
        "",
    ]
    (RESULT_ROOT / "LAIQL_G1结果.md").write_text("\n".join(markdown), encoding="utf-8")


def main() -> None:
    validate()
    evaluate()
    write_chinese_record()
    print(f"LA-IQL G1@100 评估完成：{RESULT_ROOT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
