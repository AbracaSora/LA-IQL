"""审计扩展后的五系统 G1 正式结果与专家描述性参照。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path("artifacts/g1_formal")
RESULTS = ROOT / "results_extended"
SYSTEMS = {"sft_bc", "direct_role_llm", "uniform_random", "expert_frequency", "markov_1"}
SEEDS = {42, 43, 44}


def main() -> None:
    checks: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)
        checks.append(message)

    manifest = json.loads((ROOT / "split_manifest.json").read_text(encoding="utf-8"))
    config = json.loads((RESULTS / "metric_config.json").read_text(encoding="utf-8"))
    aggregate = json.loads((RESULTS / "aggregate_metrics.json").read_text(encoding="utf-8"))
    lessons = list(csv.DictReader((RESULTS / "lesson_metrics.csv").open(encoding="utf-8-sig")))
    pairs = list(csv.DictReader((RESULTS / "paired_bootstrap.csv").open(encoding="utf-8-sig")))
    paper = list(csv.DictReader((RESULTS / "paper_baseline_table.csv").open(encoding="utf-8-sig")))
    test_ids = {str(row["lesson_id"]) for row in manifest["lessons"] if row["split"] == "test"}

    require(manifest["counts"] == {"train": 35, "validation": 5, "test": 10}, "数据划分为 35/5/10")
    require(config["formal_mode"] is True, "扩展评测启用 formal mode")
    require(set(aggregate["systems_across_seeds"]) == SYSTEMS, "五个系统均有跨种子汇总")
    require(len(lessons) == 150, "逐课例结果共 150 行")
    require({row["system"] for row in lessons} == SYSTEMS, "逐课例系统集合正确")
    require({int(row["seed"]) for row in lessons} == SEEDS, "正式种子为 42/43/44")
    require({row["lesson_id"] for row in lessons} == test_ids, "只评测冻结的十个测试课例")
    require(len(pairs) == 50, "十对系统各包含五项配对检验")
    require(all(row["seeds"] == "42|43|44" for row in pairs), "全部配对检验使用三个种子")
    require(all(int(row["lesson_clusters"]) == 10 for row in pairs), "bootstrap 以十个课例为聚类单位")
    require(all(row["holm_adjusted_p"] != "" for row in pairs), "全部检验记录 Holm 校正值")
    require(len(paper) == 5, "论文 CSV 包含五个正式系统")
    require(config["expert_train_dir"].replace("\\", "/").endswith("splits/train/data"), "专家模式仅由训练集估计")
    require(all(config[key] for key in ("code_hash", "data_hash", "trajectory_hash")), "代码、数据和轨迹哈希完整")
    require((ROOT / "expert_reference_results" / "aggregate_metrics.json").is_file(), "专家描述性参照已单独评测")
    require((Path("checkpoints/baselines/formal/lora_policy_smoke") / "baseline_meta.json").is_file(), "LoRA 策略冒烟 checkpoint 完整")

    result = {"状态": "通过", "通过检查数": len(checks), "检查项": checks}
    (RESULTS / "扩展完成审计.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# G1 扩展基线完成审计", "", "- 状态：**通过**", f"- 检查项：{len(checks)}", "", *[f"- {item}" for item in checks]]
    (RESULTS / "扩展完成审计.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"状态": "通过", "检查项": len(checks)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
