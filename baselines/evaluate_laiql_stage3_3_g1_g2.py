"""Evaluate only LAIQL stage3_3 with the frozen baseline G1/G2 metrics."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAJ_ROOT = ROOT / "traj_rd" / "formal_100" / "la_iql"
G1_RESULTS = ROOT / "artifacts" / "g1_formal_100" / "laiql_results"
G2_RESULTS = ROOT / "artifacts" / "g2_formal_100" / "laiql_results"
TRAIN_DATA = ROOT / "artifacts" / "g1_formal" / "splits" / "train" / "data"
EVAL_DATA = ROOT / "artifacts" / "g1_formal" / "splits" / "test" / "data"
SEEDS = (42, 43, 44)
LESSONS_PER_SEED = 10
CHECKPOINT = "checkpoints\\sft_stage3_3\\final"

G1_REQUIRED = {
    "metric_config.json",
    "expert_patterns_top20.json",
    "lesson_metrics.csv",
    "aggregate_metrics.json",
    "paired_bootstrap.csv",
    "paper_baseline_table.csv",
    "unit_test_report.txt",
}
G2_REQUIRED = {
    "expert_reference.json",
    "lesson_metrics.csv",
    "run_aggregate_metrics.csv",
    "aggregate_metrics.json",
    "bootstrap_results.csv",
    "smoothing_sensitivity.csv",
    "metric_config.json",
    "unit_test_report.txt",
    "paper_baseline_table.csv",
    "paper_baseline_table.tex",
    "analysis.md",
}


def trajectory_directory(seed: int) -> Path:
    return TRAJ_ROOT / f"seed{seed}"


def validate_inputs() -> None:
    errors: list[str] = []
    for seed in SEEDS:
        directory = trajectory_directory(seed)
        paths = sorted(directory.glob("*.json")) if directory.is_dir() else []
        if len(paths) != LESSONS_PER_SEED:
            errors.append(f"la_iql@{seed}: {len(paths)}/{LESSONS_PER_SEED} trajectories")
            continue
        for path in paths:
            value = json.loads(path.read_text(encoding="utf-8"))
            config = value.get("config", {})
            checks = {
                "system_id": value.get("system_id") == "la_iql",
                "generation_seed": value.get("generation_seed") == seed,
                "checkpoint": config.get("checkpoint") == CHECKPOINT,
                "max_steps": config.get("max_steps") == 100,
                "end_min_step": config.get("end_min_step") == 50,
                "generation_mode": config.get("generation_mode") == "candidate_rerank",
                "candidates_per_role": config.get("candidates_per_role") == 3,
                "complete": value.get("ended_by") in {"END", "max_steps"},
            }
            errors.extend(f"{path}: {name} mismatch" for name, ok in checks.items() if not ok)
    if errors:
        raise RuntimeError("LAIQL G1/G2 input audit failed:\n" + "\n".join(errors))


def source_arguments() -> list[str]:
    arguments: list[str] = []
    for seed in SEEDS:
        arguments.extend(["--source", f"la_iql@{seed}={trajectory_directory(seed)}"])
    return arguments


def metric_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "-1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    return environment


def run_evaluations() -> None:
    sources = source_arguments()
    environment = metric_environment()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.evaluation.evaluate_g1",
            "--expert-train-dir",
            str(TRAIN_DATA),
            "--output-dir",
            str(G1_RESULTS),
            "--bootstrap-samples",
            "10000",
            *sources,
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.evaluation.evaluate_g2",
            "--expert-train-dir",
            str(TRAIN_DATA),
            "--expert-eval-dir",
            str(EVAL_DATA),
            "--reference-system",
            "la_iql",
            "--output-dir",
            str(G2_RESULTS),
            "--bootstrap-samples",
            "10000",
            *sources,
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def g1_unit_tests_pass(path: Path) -> bool:
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        separator = lines.index("")
    except ValueError:
        return False
    tests = [line for line in lines[separator + 1 :] if line]
    return (
        len(tests) >= 2
        and all(line.startswith("PASS:") for line in tests[:-1])
        and tests[-1].endswith(" tests passed")
    )


def audit_outputs() -> None:
    checks: list[tuple[bool, str]] = []
    g1_missing = sorted(name for name in G1_REQUIRED if not (G1_RESULTS / name).is_file())
    g2_missing = sorted(name for name in G2_REQUIRED if not (G2_RESULTS / name).is_file())
    checks.extend(
        [
            (not g1_missing, f"G1 required files present; missing={g1_missing}"),
            (not g2_missing, f"G2 required files present; missing={g2_missing}"),
        ]
    )

    g1_config = json.loads((G1_RESULTS / "metric_config.json").read_text(encoding="utf-8"))
    g2_config = json.loads((G2_RESULTS / "metric_config.json").read_text(encoding="utf-8"))
    expected_runs = {f"la_iql@{seed}" for seed in SEEDS}
    checks.extend(
        [
            (g1_config["metric_version"] == "g1-v1", "G1 metric version is g1-v1"),
            (g1_config["bootstrap_samples"] == 10000, "G1 uses 10,000 bootstrap draws"),
            (set(g1_config["sources"]) == expected_runs, "G1 contains only the three LAIQL runs"),
            (g2_config["metric_version"] == "g2-v2", "G2 metric version is g2-v2"),
            (g2_config["primary_endpoint"] == "paired_lesson_bigram_js_mean", "G2 primary endpoint is frozen"),
            (g2_config["primary_alpha"] == 0.5, "G2 uses Jeffreys alpha=0.5"),
            (g2_config["bootstrap_samples"] == 10000, "G2 uses 10,000 bootstrap draws"),
            (g2_config["reference_system"] == "la_iql", "G2 single-system reference is LAIQL"),
            (set(g2_config["sources"]) == expected_runs, "G2 contains only the three LAIQL runs"),
        ]
    )

    g1_table = read_table(G1_RESULTS / "paper_baseline_table.csv")
    g2_table = read_table(G2_RESULTS / "paper_baseline_table.csv")
    checks.extend(
        [
            (len(g1_table) == 1 and g1_table[0]["system"] == "la_iql", "G1 table contains only LAIQL"),
            (len(g2_table) == 1 and g2_table[0]["system"] == "la_iql", "G2 table contains only LAIQL"),
            (g1_table[0]["seeds"] == "42|43|44", "G1 aggregates seeds 42/43/44"),
            (int(g1_table[0]["lessons_per_seed"]) == 10, "G1 has ten lessons per seed"),
            (int(g2_table[0]["seed_count"]) == 3, "G2 has three seeds"),
            (int(g2_table[0]["lesson_count_per_seed"]) == 10, "G2 has ten lessons per seed"),
            (g1_unit_tests_pass(G1_RESULTS / "unit_test_report.txt"), "G1 metric unit tests pass"),
            (
                all(
                    line.startswith("PASS:")
                    for line in (G2_RESULTS / "unit_test_report.txt").read_text(encoding="utf-8").splitlines()
                ),
                "G2 metric unit tests pass",
            ),
        ]
    )

    passed = all(ok for ok, _ in checks)
    payload = {
        "passed": passed,
        "checkpoint": CHECKPOINT.replace("\\", "/"),
        "system": "la_iql",
        "seeds": list(SEEDS),
        "lessons_per_seed": LESSONS_PER_SEED,
        "checks": [{"passed": ok, "check": text} for ok, text in checks],
    }
    for directory in (G1_RESULTS, G2_RESULTS):
        (directory / "completion_audit.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        lines = ["# LAIQL stage3_3 G1/G2 completion audit", ""]
        lines.extend(f"- {'PASS' if ok else 'FAIL'}: {text}" for ok, text in checks)
        (directory / "completion_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not passed:
        failed = [text for ok, text in checks if not ok]
        raise RuntimeError("LAIQL G1/G2 output audit failed:\n" + "\n".join(failed))


def main() -> None:
    validate_inputs()
    run_evaluations()
    audit_outputs()
    print(f"PASS: G1 results: {G1_RESULTS.relative_to(ROOT)}")
    print(f"PASS: G2 results: {G2_RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
