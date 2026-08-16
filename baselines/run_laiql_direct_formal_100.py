"""Run the stage3_3 LAIQL direct-generation ablation for one formal seed."""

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
    args = parser.parse_args()

    inference_rd.CHECKPOINT = Path("checkpoints/sft_stage3_3/final")
    inference_rd.SYSTEM_ID = "la_iql_direct"
    inference_rd.RUN_SEED = args.seed
    inference_rd.MAX_STEPS = 100
    inference_rd.END_MIN_STEP = 50
    inference_rd.MAX_LENGTH = 512
    inference_rd.MAX_NEW_TOKENS = 256
    inference_rd.RATIONALE_TEMPERATURE = 0
    inference_rd.POLICY_TEXT_WINDOW = 2
    inference_rd.POLICY_ACTION_WINDOW = 2
    inference_rd.ROLE_TEXT_WINDOW = 30
    inference_rd.ROLE_ACTION_WINDOW = 5
    inference_rd.LLM_TEMPERATURE = 0.8
    inference_rd.CANDIDATES_PER_ROLE = 3
    inference_rd.GENERATION_MODE = "direct"
    inference_rd.EXPERT_DATA_DIR = Path("artifacts/g1_formal/splits/test/expert_data")
    inference_rd.DATA_DIR = Path("artifacts/g1_formal/splits/test/data")
    inference_rd.TRAJ_DIR = Path(f"traj_rd/formal_100/la_iql_direct/seed{args.seed}")
    inference_rd.RESUME_CHECKPOINT_DIR = inference_rd.TRAJ_DIR / ".checkpoints"
    inference_rd.RESUME = True
    inference_rd.FORCE_RESTART = False
    inference_rd.LOCAL_ONLY = True
    inference_rd.main()


if __name__ == "__main__":
    main()
