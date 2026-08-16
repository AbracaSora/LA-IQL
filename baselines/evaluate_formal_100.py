"""在全部 @100 baseline 完成后生成统一 G1 正式结果。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
TRAJ_ROOT = ROOT / "traj_baselines" / "formal_100"
RESULTS = ROOT / "artifacts" / "g1_formal_100" / "results"
SYSTEMS = (
    "direct_role_llm",
    "constrained_teacher_prompt",
    "role_multi_agent",
    "sft_bc",
    "lora_policy",
    "lm_likelihood_rerank",
    "educhat_1_8b",
    "uniform_random",
    "expert_frequency",
    "markov_1",
)
SEEDS = (42, 43, 44)


def main() -> None:
    missing: list[str] = []
    sources: list[str] = []
    for system in SYSTEMS:
        for seed in SEEDS:
            directory = TRAJ_ROOT / system / f"seed{seed}"
            count = len(list(directory.glob("*.json"))) if directory.is_dir() else 0
            if count != 10:
                missing.append(f"{system}@{seed}: {count}/10")
            sources.extend(["--source", f"{system}@{seed}={directory}"])
    if missing:
        raise RuntimeError("@100 正式轨迹不完整：\n" + "\n".join(missing))

    command = [
        str(PYTHON),
        "-m",
        "scripts.evaluation.evaluate_g1",
        "--expert-train-dir",
        str(ROOT / "artifacts/g1_formal/splits/train/data"),
        "--output-dir",
        str(RESULTS),
        "--bootstrap-samples",
        "10000",
        *sources,
    ]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
