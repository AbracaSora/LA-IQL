"""Audit and evaluate the stage3_3 LAIQL direct-generation ablation."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAJ_ROOT = ROOT / "traj_rd" / "formal_100" / "la_iql_direct"
RESULT_ROOT = ROOT / "artifacts" / "g1_formal_100" / "laiql_direct_results"
SEEDS = (42, 43, 44)
LESSONS = 10


def validate() -> None:
    errors: list[str] = []
    for seed in SEEDS:
        directory = TRAJ_ROOT / f"seed{seed}"
        paths = sorted(directory.glob("*.json"))
        if len(paths) != LESSONS:
            errors.append(f"seed {seed}: {len(paths)}/{LESSONS} complete trajectories")
            continue
        for path in paths:
            value = json.loads(path.read_text(encoding="utf-8"))
            config = value.get("config", {})
            checks = {
                "system_id": value.get("system_id") == "la_iql_direct",
                "generation_seed": value.get("generation_seed") == seed,
                "checkpoint": config.get("checkpoint") == "checkpoints\\sft_stage3_3\\final",
                "max_steps": config.get("max_steps") == 100,
                "end_min_step": config.get("end_min_step") == 50,
                "generation_mode": config.get("generation_mode") == "direct",
                "role_text_window": config.get("role_text_window") == 30,
                "role_action_window": config.get("role_action_window") == 5,
                "policy_text_window": config.get("policy_text_window") == 2,
                "policy_action_window": config.get("policy_action_window") == 2,
                "complete": value.get("ended_by") in {"END", "max_steps"},
            }
            errors.extend(f"{path}: {name} mismatch" for name, ok in checks.items() if not ok)
            for turn in value.get("turn_records", []):
                if turn.get("selected_action_idx") != turn.get("policy_argmax_action_idx", turn.get("selected_action_idx")):
                    errors.append(f"{path}: direct turn {turn.get('turn_id')} does not use policy argmax")
    if errors:
        raise RuntimeError("LAIQL direct completion audit failed:\n" + "\n".join(errors))


def evaluate() -> None:
    sources: list[str] = []
    for seed in SEEDS:
        sources.extend(["--source", f"la_iql_direct@{seed}={TRAJ_ROOT / f'seed{seed}'}"])
    subprocess.run(
        [
            sys.executable,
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


def write_record() -> None:
    table_path = RESULT_ROOT / "paper_baseline_table.csv"
    with table_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1 or rows[0]["system"] != "la_iql_direct":
        raise RuntimeError("LAIQL direct G1 table is invalid")
    row = rows[0]
    metrics = (
        ("Distinct-1", "distinct_1"),
        ("Distinct-2", "distinct_2"),
        ("Distinct-3", "distinct_3"),
        ("Cycle-2", "cycle2_rate"),
        ("Motif", "motif_rate"),
        ("Normalized entropy", "entropy_normalized"),
        ("Coverage@20", "expert_pattern_coverage_at_20"),
    )
    cells = [
        f"{float(row[f'{key}_mean']):.4f} +/- {float(row[f'{key}_std']):.4f}"
        for _, key in metrics
    ]
    lines = [
        "# LAIQL stage3_3 direct ablation G1 results",
        "",
        "- Checkpoint: `checkpoints/sft_stage3_3/final`",
        "- Generation mode: `direct`",
        "- Scale: 3 seeds x 10 frozen test lessons",
        "- The policy argmax selects the action; the role model only realizes it as text.",
        "",
        "| Method | " + " | ".join(label for label, _ in metrics) + " |",
        "|---|" + "---:|" * len(metrics),
        "| LAIQL-direct | " + " | ".join(cells) + " |",
        "",
    ]
    (RESULT_ROOT / "LAIQL_DIRECT_G1_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    validate()
    evaluate()
    write_record()
    print(f"PASS: LAIQL direct G1 results: {RESULT_ROOT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
