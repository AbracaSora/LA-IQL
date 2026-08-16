"""Audit G2 formal artifacts against the predeclared ACL-style contract."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "g2_formal_100" / "results"
EXPECTED_SYSTEMS = {
    "uniform_random", "expert_frequency", "markov_1",
    "direct_role_llm", "constrained_teacher_prompt",
}
REQUIRED = {
    "expert_reference.json", "lesson_metrics.csv", "run_aggregate_metrics.csv",
    "aggregate_metrics.json", "bootstrap_results.csv", "smoothing_sensitivity.csv",
    "metric_config.json", "unit_test_report.txt", "paper_baseline_table.csv",
    "paper_baseline_table.tex", "analysis.md",
}


def main() -> None:
    checks: list[tuple[bool, str]] = []
    missing = sorted(name for name in REQUIRED if not (RESULTS / name).is_file())
    checks.append((not missing, f"required artifacts present; missing={missing}"))
    config = json.loads((RESULTS / "metric_config.json").read_text(encoding="utf-8"))
    checks.extend([
        (config["metric_version"] == "g2-v2", "metric version frozen at g2-v2"),
        (config["primary_endpoint"] == "paired_lesson_bigram_js_mean", "primary endpoint frozen"),
        (config["primary_alpha"] == 0.5, "Jeffreys alpha=0.5"),
        (config["bootstrap_samples"] == 10000, "10,000 bootstrap draws"),
        (config["multiple_comparison_correction"] == "Holm within metric family", "Holm correction declared"),
        (config["train_lesson_count"] == 35 and config["eval_lesson_count"] == 10, "35/10 lesson split"),
    ])
    with (RESULTS / "paper_baseline_table.csv").open(encoding="utf-8-sig", newline="") as handle:
        table = list(csv.DictReader(handle))
    checks.append(({row["system"] for row in table} == EXPECTED_SYSTEMS, "all five systems in paper table"))
    checks.append((all(int(row["seed_count"]) == 3 for row in table), "three seeds per system"))
    checks.append((all(int(row["lesson_count_per_seed"]) == 10 for row in table), "ten lessons per seed"))
    with (RESULTS / "lesson_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        details = list(csv.DictReader(handle))
    checks.append((len(details) == 5 * 3 * 10, "150 paired lesson-run rows"))
    unit_lines = (RESULTS / "unit_test_report.txt").read_text(encoding="utf-8").splitlines()
    checks.append((len(unit_lines) >= 6 and all(line.startswith("PASS:") for line in unit_lines), "metric unit tests pass"))
    passed = all(ok for ok, _ in checks)
    payload = {"passed": passed, "checks": [{"passed": ok, "check": text} for ok, text in checks]}
    (RESULTS / "completion_audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# G2 formal completion audit", ""] + [f"- {'PASS' if ok else 'FAIL'}: {text}" for ok, text in checks]
    (RESULTS / "completion_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError("G2 formal audit failed")
    print(f"PASS: {len(checks)} G2 formal checks")


if __name__ == "__main__":
    main()
