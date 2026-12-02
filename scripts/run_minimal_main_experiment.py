"""Run one LA-IQL training stage with an explicit device and output root.

This is the smallest supported entry point for a fresh checkout.  It keeps the
existing training loop and stage contract, while making the stage/device choice
available from the command line (including Apple MPS and CPU).
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import torch

from scripts.training import sft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = sft.get_stage_config(args.stage)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    else:
        device = args.device
    config = replace(config, device=device)

    print(f"stage={args.stage} device={device} data={config.data_dir}")
    if args.dry_run:
        return
    sft.run_training(config, training_stage=args.stage)


if __name__ == "__main__":
    main()
