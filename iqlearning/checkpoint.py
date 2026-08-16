"""Training checkpoint persistence helpers.

Keeping serialization here leaves training entry points focused on model setup,
optimization, and evaluation.  The epoch snapshot intentionally does not merge
LoRA adapters, because doing so would invalidate the optimizer's parameters.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel

from iqlearning.model import get_causal_lm_encoder, save_rationale_checkpoint


def merge_lora_into_backbone(model: Any) -> None:
    """Merge LoRA weights into a dense causal LM for inference checkpoints."""
    if isinstance(model.causal_lm, PeftModel):
        model.causal_lm = model.causal_lm.merge_and_unload()
        model.encoder = get_causal_lm_encoder(model.causal_lm)


def save_checkpoint(
    model: Any,
    tokenizer: Any,
    output_dir: Path,
    tag: str,
    *,
    base_model: str,
) -> None:
    """Save a dense, inference-compatible rationale model checkpoint."""
    ckpt_dir = output_dir / tag
    merge_lora_into_backbone(model)
    # ``base_model`` must remain a loadable pretrained model identifier.  The
    # rationale checkpoint contains the actual trained state dict.
    save_rationale_checkpoint(
        model,
        tokenizer,
        ckpt_dir,
        base_model=base_model,
    )


def save_epoch_checkpoint(
    model: Any,
    tokenizer: Any,
    output_dir: Path,
    *,
    epoch: int,
    config: Any,
    training_stage: int,
) -> Path:
    """Save an epoch snapshot without mutating the in-memory training model."""
    ckpt_dir = output_dir / f"epoch_{epoch:03d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    causal_lm_dir = ckpt_dir / "causal_lm"
    if isinstance(model.causal_lm, PeftModel):
        model.causal_lm.save_pretrained(causal_lm_dir)
        checkpoint_format = "peft_adapter"
    else:
        causal_lm_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.causal_lm.state_dict(), causal_lm_dir / "state_dict.pt")
        checkpoint_format = "causal_lm_state_dict"

    torch.save(
        {
            "rationale_pooler": model.rationale_pooler.state_dict(),
            "policy_head": model.policy_head.state_dict(),
        },
        ckpt_dir / "dual_head.pt",
    )
    tokenizer.save_pretrained(ckpt_dir / "tokenizer")

    serialized_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(config).items()
    }
    metadata = {
        "format": checkpoint_format,
        "training_stage": training_stage,
        "epoch": epoch,
        "base_model": config.model,
        "init_checkpoint": (
            str(config.init_checkpoint) if config.init_checkpoint is not None else None
        ),
        "stage_config": serialized_config,
    }
    (ckpt_dir / "epoch_meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return ckpt_dir
