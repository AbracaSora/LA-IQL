"""Reproduce the completed low-cost G2 formal baseline evaluation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAJ_ROOT = ROOT / "traj_baselines" / "formal_100"
RESULTS = ROOT / "artifacts" / "g2_formal_100" / "results"
SYSTEMS = (
    "uniform_random",
    "expert_frequency",
    "markov_1",
    "direct_role_llm",
    "constrained_teacher_prompt",
    "lm_likelihood_rerank",
)
SEEDS = (42, 43, 44)
LESSONS_PER_RUN = 10


def main() -> None:
    sources: list[str] = []
    missing: list[str] = []
    for system in SYSTEMS:
        for seed in SEEDS:
            directory = TRAJ_ROOT / system / f"seed{seed}"
            count = len(list(directory.glob("*.json"))) if directory.is_dir() else 0
            if count != LESSONS_PER_RUN:
                missing.append(f"{system}@{seed}: {count}/{LESSONS_PER_RUN}")
            sources.extend(["--source", f"{system}@{seed}={directory}"])
    if missing:
        raise RuntimeError("G2 formal trajectories incomplete:\n" + "\n".join(missing))
    command = [
        sys.executable,
        "-m",
        "scripts.evaluation.evaluate_g2",
        "--expert-train-dir", str(ROOT / "artifacts/g1_formal/splits/train/data"),
        "--expert-eval-dir", str(ROOT / "artifacts/g1_formal/splits/test/data"),
        "--reference-system", "markov_1",
        "--output-dir", str(RESULTS),
        "--bootstrap-samples", "10000",
        *sources,
    ]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
