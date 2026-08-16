"""按冻结的 G1@100 协议运行 LA-IQL；供 PowerShell 三种子调度器调用。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.inference import inference_rd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/sft_stage3_3/final"),
        help="RationaleDualHead checkpoint used for the rollout.",
    )
    parser.add_argument("--system-id", default="la_iql")
    parser.add_argument(
        "--trajectory-root",
        type=Path,
        default=Path("traj_rd/formal_100/la_iql"),
        help="Parent directory; each seed is written below seed{N}.",
    )
    parser.add_argument(
        "--generation-mode",
        choices=inference_rd.GENERATION_MODES,
        default="direct",
    )
    parser.add_argument(
        "--rationale-temperature",
        type=float,
        default=0.0,
        help=(
            "Sampling temperature for rationale generation. The frozen legacy default is 0; "
            "the current Stage-3 workflow passes 0.6 explicitly."
        ),
    )
    args = parser.parse_args()

    inference_rd.CHECKPOINT = args.checkpoint
    inference_rd.SYSTEM_ID = args.system_id
    inference_rd.RUN_SEED = args.seed
    inference_rd.MAX_STEPS = 100
    inference_rd.END_MIN_STEP = 50
    inference_rd.MAX_LENGTH = 512
    inference_rd.MAX_NEW_TOKENS = 256
    if args.rationale_temperature < 0:
        raise ValueError("--rationale-temperature 必须大于或等于 0")
    inference_rd.RATIONALE_TEMPERATURE = args.rationale_temperature
    inference_rd.POLICY_TEXT_WINDOW = 2
    inference_rd.POLICY_ACTION_WINDOW = 2
    inference_rd.ROLE_TEXT_WINDOW = 30
    inference_rd.ROLE_ACTION_WINDOW = 5
    inference_rd.LLM_TEMPERATURE = 0.8
    inference_rd.CANDIDATES_PER_ROLE = 3
    inference_rd.GENERATION_MODE = args.generation_mode
    inference_rd.EXPERT_DATA_DIR = Path("artifacts/g1_formal/splits/test/expert_data")
    inference_rd.DATA_DIR = Path("artifacts/g1_formal/splits/test/data")
    inference_rd.TRAJ_DIR = args.trajectory_root / f"seed{args.seed}"
    inference_rd.RESUME_CHECKPOINT_DIR = inference_rd.TRAJ_DIR / ".checkpoints"
    inference_rd.RESUME = True
    inference_rd.FORCE_RESTART = False
    inference_rd.LOCAL_ONLY = True
    inference_rd.main()


if __name__ == "__main__":
    main()
