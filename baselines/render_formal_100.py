"""把 G1@100 baseline 结果渲染为论文 LaTeX 表和中文说明。"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "g1_formal_100" / "results"


def number(row: dict[str, str], metric: str) -> str:
    value = float(row[f"{metric}_mean"])
    deviation = float(row[f"{metric}_std"])
    return f"{value:.3f} $\\pm$ {deviation:.3f}"


def latex_escape(value: str) -> str:
    return value.replace("_", "\\_")


def main() -> None:
    table_path = RESULTS / "paper_baseline_table.csv"
    rows = list(csv.DictReader(table_path.open(encoding="utf-8-sig")))
    if len(rows) != 10:
        raise RuntimeError(f"论文表必须包含10个baseline，当前为{len(rows)}")

    metrics = (
        ("distinct_2", "Distinct-2"),
        ("cycle2_rate", "Cycle-2"),
        ("motif_rate", "Motif"),
        ("entropy_normalized", "Entropy"),
        ("expert_pattern_coverage_at_20", "Coverage@20"),
    )
    tex = [
        "% 由 baselines/render_formal_100.py 自动生成，请勿手工改数值。",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{G1@100 baseline results over three random seeds. Values are mean $\\pm$ population standard deviation across seeds; each seed contains the same ten held-out lessons. Higher interaction diversity does not necessarily indicate better teaching quality.}",
        "\\label{tab:g1-baseline-100}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Distinct-2 $\\uparrow$ & Cycle-2 $\\downarrow$ & Motif $\\downarrow$ & Entropy $\\uparrow$ & Coverage@20 $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for row in sorted(rows, key=lambda item: item["system"]):
        cells = [latex_escape(row["system"]), *(number(row, metric) for metric, _ in metrics)]
        tex.append(" & ".join(cells) + " \\\\")
    tex.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    (RESULTS / "paper_baseline_table.tex").write_text("\n".join(tex), encoding="utf-8")

    markdown = [
        "# G1@100 Baseline 正式结果说明",
        "",
        "## 实验口径",
        "",
        "结果包含 10 个 baseline、3 个随机种子和每个种子相同的 10 个冻结测试课例。表中数值为种子级课例宏平均的均值与总体标准差。配对 bootstrap 以课例为重采样簇，并保留簇内三个共享种子。",
        "",
        "## 论文表",
        "",
        "| Baseline | Distinct-2 | Cycle-2 | Motif | Entropy | Coverage@20 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: item["system"]):
        values = [number(row, metric).replace("$\\pm$", "±") for metric, _ in metrics]
        markdown.append("| " + " | ".join([row["system"], *values]) + " |")
    markdown.extend(
        [
            "",
            "## 解释边界",
            "",
            "G1 衡量课堂动作序列的交互结构，不单独代表教学质量。均匀随机策略可能获得较高多样性，因此正文结论必须同时结合循环率、重复 motif、专家模式覆盖率及配对置信区间。不得把诊断性 baseline 的高多样性解释成更优教学策略。",
            "",
            "具体系统对的差值、95% 置信区间、效应量、bootstrap p 值和按指标跨 45 个系统对进行的 Holm 校正结果见 `paired_bootstrap.csv`。",
            "",
            "## 统计局限",
            "",
            "配对推断的有效重采样单位是 10 个测试课例，而不是 3 个种子乘 10 个课例得到的 30 个独立样本。三个种子保留在同一课例簇内，用于降低生成随机性，但不能扩大课例层面的样本量。小样本和跨 45 个系统对的 Holm 校正会降低统计功效；未显著不等于方法等效，显著结果也应同时报告效应量与置信区间。",
            "",
            "## 数据使用披露",
            "",
            "同一批 10 个测试课例此前已用于 @20 探索性分析；本次 @100 是冻结后的中程稳健性扩展，而不是完全未触碰测试集的首次确认性实验。论文中必须明确披露这一点。",
        ]
    )
    (RESULTS / "正式结果说明.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
