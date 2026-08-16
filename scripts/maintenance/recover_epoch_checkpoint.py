"""Rebuild a dense LA-IQL checkpoint from an epoch LoRA snapshot.

An ``epoch_NNN`` directory only contains the LoRA adapter and the two custom
heads.  Reconstructing it therefore also requires the dense checkpoint used to
initialize that training stage.
"""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import Any


# ============================ 恢复配置 ============================
# 只需按实际情况修改下面三个路径，然后直接运行本文件。
EPOCH_CHECKPOINT = Path("checkpoints/sft_stage3_5/epoch_002")
INIT_CHECKPOINT = Path("checkpoints/sft_stage2/final")
OUTPUT_CHECKPOINT = Path("checkpoints/sft_stage3_5/recovered_epoch_002_final")

# 通常保持 None，脚本会读取 epoch_meta.json 中记录的 base_model。
BASE_MODEL_OVERRIDE: str | None = None

# 内存充足时使用 "cpu"；显存足够也可以改为 "cuda"。
DEVICE = "cpu"
LOCAL_FILES_ONLY = False
TRUST_REMOTE_CODE = True

# 如果原 final 中的生成验收报告仍完好，可填写其路径；否则保持 None。
GENERATION_VALIDATION: Path | None = None

# 保存后重新加载一次，检查恢复出的 checkpoint 是否可被项目加载器读取。
VERIFY_LOAD = True


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def read_json_object(path: Path, description: str) -> dict[str, Any]:
    require_file(path, description)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{description} must contain a JSON object: {path}")
    return value


def validate_inputs(epoch_dir: Path, init_dir: Path, output_dir: Path) -> None:
    if not epoch_dir.is_dir():
        raise NotADirectoryError(f"Epoch checkpoint directory does not exist: {epoch_dir}")
    if not init_dir.is_dir():
        raise NotADirectoryError(f"Initial dense checkpoint does not exist: {init_dir}")

    require_file(epoch_dir / "epoch_meta.json", "epoch metadata")
    require_file(epoch_dir / "causal_lm" / "adapter_config.json", "PEFT adapter config")
    require_file(
        epoch_dir / "causal_lm" / "adapter_model.safetensors",
        "PEFT adapter weights",
    )
    require_file(epoch_dir / "dual_head.pt", "dual-head weights")
    require_file(epoch_dir / "tokenizer" / "tokenizer_config.json", "epoch tokenizer")
    require_file(init_dir / "meta.json", "initial checkpoint metadata")
    require_file(init_dir / "rationale_dual_head.pt", "initial dense model weights")

    epoch_resolved = epoch_dir.resolve()
    init_resolved = init_dir.resolve()
    output_resolved = output_dir.resolve()
    if output_resolved in (epoch_resolved, init_resolved):
        raise ValueError("Output must differ from the epoch and initial checkpoints")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. "
                "Choose a new directory; this script never overwrites a checkpoint."
            )


def main() -> None:
    epoch_dir = EPOCH_CHECKPOINT
    init_dir = INIT_CHECKPOINT
    output_dir = OUTPUT_CHECKPOINT
    validate_inputs(epoch_dir, init_dir, output_dir)

    epoch_meta = read_json_object(epoch_dir / "epoch_meta.json", "epoch metadata")
    if epoch_meta.get("format") != "peft_adapter":
        raise ValueError(
            "This recovery script expects epoch_meta.json format='peft_adapter', "
            f"got {epoch_meta.get('format')!r}"
        )
    base_model = BASE_MODEL_OVERRIDE or epoch_meta.get("base_model")
    if not isinstance(base_model, str) or not base_model:
        raise ValueError("No valid base model was provided or recorded in epoch_meta.json")

    recorded_init = epoch_meta.get("init_checkpoint")
    if recorded_init:
        print(f"Recorded initial checkpoint: {recorded_init}")
    print(f"Selected initial checkpoint: {init_dir}")

    if GENERATION_VALIDATION is not None:
        report = read_json_object(
            GENERATION_VALIDATION,
            "generation validation report",
        )
        if "passed" not in report or "valid_rate" not in report:
            raise ValueError(
                "Generation validation report must contain 'passed' and 'valid_rate'"
            )

    # Heavy imports are intentionally delayed so `--help` and input validation
    # do not initialize PyTorch or allocate model memory.
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    from iqlearning.model import (
        get_causal_lm_encoder,
        load_rationale_checkpoint,
        save_rationale_checkpoint,
    )

    print(f"Loading initial dense checkpoint: {init_dir}")
    model, _ = load_rationale_checkpoint(
        init_dir,
        device=DEVICE,
        trust_remote_code=TRUST_REMOTE_CODE,
        local_files_only=LOCAL_FILES_ONLY,
    )

    tokenizer_kwargs: dict[str, Any] = {
        "trust_remote_code": TRUST_REMOTE_CODE,
    }
    if LOCAL_FILES_ONLY:
        tokenizer_kwargs["local_files_only"] = True
    tokenizer = AutoTokenizer.from_pretrained(
        epoch_dir / "tokenizer",
        **tokenizer_kwargs,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    embedding_rows = model.causal_lm.get_input_embeddings().num_embeddings
    if embedding_rows < len(tokenizer):
        print(f"Expanding token embeddings: {embedding_rows} -> {len(tokenizer)}")
        model.causal_lm.resize_token_embeddings(len(tokenizer))

    print(f"Loading and merging LoRA adapter: {epoch_dir / 'causal_lm'}")
    model.causal_lm = PeftModel.from_pretrained(
        model.causal_lm,
        epoch_dir / "causal_lm",
        is_trainable=False,
    )

    heads = torch.load(
        epoch_dir / "dual_head.pt",
        map_location=DEVICE,
        weights_only=True,
    )
    if not isinstance(heads, dict) or set(heads) != {"rationale_pooler", "policy_head"}:
        raise ValueError(
            "dual_head.pt must contain exactly 'rationale_pooler' and 'policy_head'"
        )
    model.rationale_pooler.load_state_dict(heads["rationale_pooler"], strict=True)
    model.policy_head.load_state_dict(heads["policy_head"], strict=True)

    model.causal_lm = model.causal_lm.merge_and_unload()
    model.encoder = get_causal_lm_encoder(model.causal_lm)
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    incomplete_marker = output_dir / ".recovery_incomplete"
    incomplete_marker.write_text(
        "Recovery did not finish. Remove this directory before retrying.\n",
        encoding="utf-8",
    )
    print(f"Saving recovered dense checkpoint: {output_dir}")
    save_rationale_checkpoint(
        model,
        tokenizer,
        output_dir,
        base_model=base_model,
    )

    recovery_meta = {
        "source_epoch_checkpoint": str(epoch_dir.resolve()),
        "source_init_checkpoint": str(init_dir.resolve()),
        "base_model": base_model,
        "training_stage": epoch_meta.get("training_stage"),
        "epoch": epoch_meta.get("epoch"),
        "recorded_init_checkpoint": epoch_meta.get("init_checkpoint"),
    }
    (output_dir / "recovery_meta.json").write_text(
        json.dumps(recovery_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if GENERATION_VALIDATION is not None:
        shutil.copy2(
            GENERATION_VALIDATION,
            output_dir / "generation_validation.json",
        )
    incomplete_marker.unlink()

    if VERIFY_LOAD:
        print("Reloading recovered checkpoint for verification...")
        del heads, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        verified_model, verified_tokenizer = load_rationale_checkpoint(
            output_dir,
            device=DEVICE,
            trust_remote_code=TRUST_REMOTE_CODE,
            local_files_only=LOCAL_FILES_ONLY,
        )
        del verified_model, verified_tokenizer
        print("Reload verification passed.")

    print(f"Recovery complete: {output_dir}")


if __name__ == "__main__":
    main()
