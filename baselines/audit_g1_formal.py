"""Audit the completed formal G1 baseline artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path("artifacts/g1_formal")
RESULTS = ROOT / "results"
SEEDS = {42, 43, 44}
SYSTEMS = {"sft_bc", "direct_role_llm"}


def require(condition: bool, message: str, checks: list[dict]) -> None:
    checks.append({"check": message, "passed": bool(condition)})
    if not condition:
        raise AssertionError(message)


def main() -> None:
    checks: list[dict] = []
    manifest = json.loads((ROOT / "split_manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "split_audit.json").read_text(encoding="utf-8"))
    config = json.loads((RESULTS / "metric_config.json").read_text(encoding="utf-8"))
    aggregate = json.loads((RESULTS / "aggregate_metrics.json").read_text(encoding="utf-8"))
    patterns = json.loads((RESULTS / "expert_patterns_top20.json").read_text(encoding="utf-8"))
    lesson_rows = list(
        csv.DictReader((RESULTS / "lesson_metrics.csv").open(encoding="utf-8-sig"))
    )
    pair_rows = list(
        csv.DictReader((RESULTS / "paired_bootstrap.csv").open(encoding="utf-8-sig"))
    )
    paper_rows = list(
        csv.DictReader((RESULTS / "paper_baseline_table.csv").open(encoding="utf-8-sig"))
    )

    require(manifest["counts"] == {"train": 35, "test": 10, "validation": 5}, "split 为 35/5/10", checks)
    require(all(not values for values in audit["lesson_overlap"].values()), "三个 split 的 lesson 交集为零", checks)
    test_ids = {
        row["lesson_id"] for row in manifest["lessons"] if row["split"] == "test"
    }
    require(not test_ids.intersection({"4703", "4707"}), "已查看 smoke 课例不在正式 test", checks)

    trajectory_rows = []
    for path in sorted(Path("traj_baselines/formal").glob("*/*/*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        trajectory_rows.append(value)
        records = value["turn_records"]
        require(
            [row["turn_id"] for row in records] == list(range(1, len(records) + 1)),
            f"turn 顺序合法: {path}",
            checks,
        )
    require(len(trajectory_rows) == 60, "存在 60 条正式轨迹", checks)
    require({row["system_id"] for row in trajectory_rows} == SYSTEMS, "系统集合正确", checks)
    require({int(row["generation_seed"]) for row in trajectory_rows} == SEEDS, "seed 集合为 42/43/44", checks)
    for system in SYSTEMS:
        for seed in SEEDS:
            subset = [
                row for row in trajectory_rows
                if row["system_id"] == system and int(row["generation_seed"]) == seed
            ]
            require(len(subset) == 10, f"{system}@{seed} 含 10 个课例", checks)
            require({str(row["lesson_id"]) for row in subset} == test_ids, f"{system}@{seed} 使用冻结 test", checks)
    shared_config = {
        (
            row["config"]["api_model"],
            row["config"]["max_steps"],
            row["config"]["min_end_step"],
            row["config"]["temperature"],
            row["config"]["text_window"],
            row["config"]["action_window"],
        )
        for row in trajectory_rows
    }
    require(len(shared_config) == 1, "两个系统共享生成与终止配置", checks)

    required_results = {
        "metric_config.json",
        "expert_patterns_top20.json",
        "lesson_metrics.csv",
        "aggregate_metrics.json",
        "paired_bootstrap.csv",
        "unit_test_report.txt",
        "paper_baseline_table.csv",
        "paper_baseline_table.tex",
        "analysis.md",
    }
    require(
        all((RESULTS / name).is_file() and (RESULTS / name).stat().st_size > 0 for name in required_results),
        "正式结果与论文表格文件齐全",
        checks,
    )
    require(config["formal_mode"] is True, "G1 evaluator 使用 formal mode", checks)
    require(config["expert_train_dir"].endswith("splits\\train\\data"), "专家模式仅来自 train split", checks)
    require(len(patterns["patterns"]) == 20, "专家 Top-20 模式完整", checks)
    require(len(lesson_rows) == 60, "逐课指标为 60 行", checks)
    require(len(pair_rows) == 5, "正式配对比较覆盖 5 个主指标", checks)
    require(all(row["seeds"] == "42|43|44" for row in pair_rows), "bootstrap 使用全部三个 seed", checks)
    require(all(int(row["lesson_clusters"]) == 10 for row in pair_rows), "bootstrap 单位为 10 个 lesson cluster", checks)
    require(all(row.get("holm_adjusted_p", "") != "" for row in pair_rows), "Holm 校正已记录", checks)
    require(set(aggregate["systems_across_seeds"]) == SYSTEMS, "跨 seed 汇总系统完整", checks)
    require(len(paper_rows) == 2, "论文 CSV 含两个 baseline", checks)
    require("11/11 tests passed" in (RESULTS / "unit_test_report.txt").read_text(encoding="utf-8"), "G1 单元测试 11/11", checks)
    require(config.get("code_hash") not in (None, ""), "代码 SHA-256 已记录", checks)
    require(config.get("data_hash") not in (None, ""), "训练专家数据 SHA-256 已记录", checks)
    require(config.get("trajectory_hash") not in (None, ""), "轨迹 SHA-256 已记录", checks)

    output = {
        "status": "PASS",
        "checks_passed": len(checks),
        "checks": checks,
        "split_version": manifest["split_version"],
        "systems": sorted(SYSTEMS),
        "seeds": sorted(SEEDS),
        "test_lessons": sorted(test_ids),
        "trajectory_count": len(trajectory_rows),
        "code_hash": config["code_hash"],
        "data_hash": config["data_hash"],
        "trajectory_hash": config["trajectory_hash"],
    }
    (RESULTS / "completion_audit.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# G1 正式 baseline 完成审计",
        "",
        f"- 状态：**PASS**",
        f"- 通过检查：{len(checks)} 项",
        f"- 正式轨迹：{len(trajectory_rows)} 条",
        f"- 测试课例：{len(test_ids)} 个",
        f"- 系统：{', '.join(sorted(SYSTEMS))}",
        f"- Seeds：{', '.join(map(str, sorted(SEEDS)))}",
        "",
        "所有切分、共享配置、轨迹、指标、bootstrap、多重校正、代码/数据 hash 和论文表格检查均通过。",
    ]
    (RESULTS / "completion_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "checks": len(checks)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
