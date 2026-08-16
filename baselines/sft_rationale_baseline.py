"""Train, roll out, and audit the matched SFT-Rationale baseline.

The baseline reuses the LA-IQL rationale dual-head architecture and its
three-stage, six-epoch schedule.  It deliberately removes every objective or
training path that is specific to the proposed method: TD/IQ-Learn,
cross-head consistency, self-generated rationale conditioning, wrong-prefix
recovery, and Q-value semantics.  What remains is teacher-forced rationale LM
supervision, canonical action-template MLE, and 31-way action supervision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.inference import inference_rd
from scripts.training import sft
from iqlearning.actions import action_to_label
from iqlearning.data import load_sft_samples
from iqlearning.model import POLICY_DIM


ROOT = Path(__file__).resolve().parents[1]
BASELINE_ID = "sft_rationale"
DISPLAY_NAME = "SFT-Rationale (capacity- and budget-matched)"
FORMAL_SEEDS = (42, 43, 44)
TRAIN_DATA_DIR = Path("artifacts/g1_formal/splits/train/data")
VALIDATION_DATA_DIR = Path("artifacts/g1_formal/splits/validation/data")
TEST_DATA_DIR = Path("artifacts/g1_formal/splits/test/data")
TEST_EXPERT_DIR = Path("artifacts/g1_formal/splits/test/expert_data")
CHECKPOINT_PARENT = Path("checkpoints/baselines/formal")
TRAJECTORY_PARENT = Path("traj_baselines/formal_100/sft_rationale")
MATCHED_LAIQL_CHECKPOINT_PARENT = Path("checkpoints/baselines/formal")
MATCHED_LAIQL_TRAJECTORY_PARENT = Path("traj_rd/formal_100_matched/la_iql")
ARTIFACT_DIR = Path("artifacts/sft_rationale_formal_100")
PREFLIGHT_DIR = Path("artifacts/sft_rationale_preflight")
CONTRACT_PATH = Path("baselines/contracts/sft_rationale_capacity_budget_v1.json")

FORBIDDEN_OBJECTIVES = {
    "consistency_loss_weight": 0.0,
    "td_loss_weight": 0.0,
    "policy_self_gen_ratio": 0.0,
    "recovery_loss_weight": 0.0,
    "recovery_error_token_ratio": 0.0,
    "recovery_step_ratio": 0.0,
}


def checkpoint_root(seed: int) -> Path:
    return CHECKPOINT_PARENT / f"sft_rationale_seed{seed}"


def trajectory_root(seed: int) -> Path:
    return TRAJECTORY_PARENT / f"seed{seed}"


def build_stage_configs(
    seed: int,
    *,
    device: str | None = None,
    local_only: bool = False,
) -> dict[int, sft.StageConfig]:
    """Build the frozen three-stage matched-SFT schedule for one seed."""

    if seed not in FORMAL_SEEDS:
        raise ValueError(f"正式 seed 必须为 {FORMAL_SEEDS}，当前为 {seed}")

    root = checkpoint_root(seed)
    configs: dict[int, sft.StageConfig] = {}
    for stage in (1, 2, 3):
        reference = sft.get_stage_config(stage)
        output_dir = root / f"stage{stage}"
        init_checkpoint = None if stage == 1 else configs[stage - 1].output_dir / "final"
        configs[stage] = replace(
            reference,
            name=f"{DISPLAY_NAME} {stage}/3",
            data_dir=TRAIN_DATA_DIR,
            validation_data_dir=VALIDATION_DATA_DIR,
            val_ratio=0.0,
            output_dir=output_dir,
            init_checkpoint=init_checkpoint,
            seed=seed,
            device=device,
            local_only=local_only,
            consistency_loss_weight=0.0,
            td_loss_weight=0.0,
            policy_teacher_ratio=1.0,
            policy_self_gen_ratio=0.0,
            policy_gen_detach_backbone=True,
            recovery_loss_weight=0.0,
            recovery_error_token_ratio=0.0,
            recovery_step_ratio=0.0,
        )
    validate_matched_contract(configs)
    return configs


def validate_matched_contract(configs: dict[int, sft.StageConfig]) -> None:
    """Fail closed if the baseline drifts away from its matched contract."""

    if set(configs) != {1, 2, 3}:
        raise ValueError(f"{DISPLAY_NAME} 必须包含 stage 1/2/3")

    contract = load_frozen_contract()
    if contract.get("method_id") != BASELINE_ID or contract.get("display_name") != DISPLAY_NAME:
        raise ValueError("静态契约的方法身份与代码不一致")
    capacity = contract["capacity_contract"]
    if (
        capacity.get("model") != sft.get_stage_config(1).model
        or capacity.get("architecture") != "RationaleDualHeadLLM"
        or capacity.get("policy_classes") != POLICY_DIM
        or capacity.get("train_backbone") != "lora"
        or capacity.get("lora_r") != sft.LORA_R
        or capacity.get("lora_alpha") != sft.LORA_ALPHA
        or capacity.get("lora_dropout") != sft.LORA_DROPOUT
        or capacity.get("lora_target_modules") != sft.LORA_TARGET_MODULES
    ):
        raise ValueError("静态契约的容量参数与训练实现不一致")

    budget = contract["budget_contract"]
    if (
        budget.get("formal_seeds") != list(FORMAL_SEEDS)
        or budget.get("stages") != [1, 2, 3]
        or budget.get("total_epochs") != 6
        or budget.get("physical_batch_size_by_stage") != [1, 1, 1]
        or budget.get("gradient_accumulation_steps_by_stage") != [4, 4, 4]
        or budget.get("effective_batch_size_by_stage") != [4, 4, 4]
        or budget.get("max_length") != 512
        or budget.get("optimizer") != "AdamW"
        or budget.get("gradient_clip") != 1.0
        or budget.get("epochs_per_stage") != [2, 2, 2]
        or budget.get("learning_rates") != [0.0001, 0.0001, 0.00005]
    ):
        raise ValueError("静态契约的公共预算参数与训练实现不一致")

    matched_fields = (
        "model",
        "train_backbone",
        "epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "max_length",
        "lr",
        "grad_clip",
        "policy_loss_weight",
        "lm_action_class_loss_weight",
        "action_token_loss_weight",
        "structure_token_loss_weight",
        "rationale_end_token_loss_weight",
        "action_boundary_token_loss_weight",
    )
    for stage, config in configs.items():
        reference = sft.get_stage_config(stage)
        if config.data_dir != TRAIN_DATA_DIR:
            raise ValueError(f"stage{stage} 未使用冻结的 formal train split")
        if config.validation_data_dir != VALIDATION_DATA_DIR or config.val_ratio != 0:
            raise ValueError(f"stage{stage} 未使用冻结的 lesson-disjoint validation split")
        for field in matched_fields:
            if getattr(config, field) != getattr(reference, field):
                raise ValueError(f"stage{stage}.{field} 未与 LA-IQL 训练预算匹配")
        frozen_stage = budget["stage_schedule"].get(str(stage), {})
        frozen_stage_fields = (
            "epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "lr",
            "policy_loss_weight",
            "lm_action_class_loss_weight",
            "action_token_loss_weight",
            "structure_token_loss_weight",
            "rationale_end_token_loss_weight",
            "action_boundary_token_loss_weight",
        )
        for field in frozen_stage_fields:
            if frozen_stage.get(field) != getattr(config, field):
                raise ValueError(f"stage{stage}.{field} 与静态预算契约不一致")
        for field, expected in FORBIDDEN_OBJECTIVES.items():
            if getattr(config, field) != expected:
                raise ValueError(f"stage{stage}.{field} 必须为 {expected}")
        if config.policy_teacher_ratio != 1.0:
            raise ValueError(f"stage{stage} 必须仅使用 teacher rationale")
        sft.validate_stage_config(config)

    if configs[1].init_checkpoint is not None:
        raise ValueError("stage1 不得从 LA-IQL 或其他 baseline checkpoint 初始化")
    for stage in (2, 3):
        expected = configs[stage - 1].output_dir / "final"
        if configs[stage].init_checkpoint != expected:
            raise ValueError(f"stage{stage} checkpoint 链不闭合")


def _serialize_config(config: sft.StageConfig) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(config).items()
    }


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_frozen_contract() -> dict[str, Any]:
    path = ROOT / CONTRACT_PATH
    if not path.is_file():
        raise FileNotFoundError(f"缺少冻结契约: {path}")
    contract = json.loads(path.read_text(encoding="utf-8"))
    if contract.get("schema_version") != "sft-rationale-capacity-budget-matched-v1":
        raise RuntimeError("未知的 SFT-Rationale 契约版本")
    return contract


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"训练目录没有 JSON: {directory}")
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _lesson_ids(directory: Path) -> set[str]:
    return {path.stem.split("_")[0] for path in directory.glob("*.json")}


def analyze_data_contract() -> dict[str, Any]:
    """Return fail-closed split, eligibility, and action-coverage evidence."""

    contract = load_frozen_contract()["data_contract"]
    directories = {
        "train": ROOT / TRAIN_DATA_DIR,
        "validation": ROOT / VALIDATION_DATA_DIR,
        "test": ROOT / TEST_DATA_DIR,
    }
    declared_directories = {
        "train": Path(contract["train_data"]),
        "validation": Path(contract["validation_data"]),
        "test": Path(contract["test_data"]),
    }
    runtime_directories = {
        "train": TRAIN_DATA_DIR,
        "validation": VALIDATION_DATA_DIR,
        "test": TEST_DATA_DIR,
    }
    if declared_directories != runtime_directories:
        raise RuntimeError("静态契约的数据目录与运行时代码不一致")
    lesson_sets = {name: _lesson_ids(path) for name, path in directories.items()}
    expected_counts = contract["expected_lesson_counts"]
    for name, lessons in lesson_sets.items():
        if len(lessons) != int(expected_counts[name]):
            raise RuntimeError(
                f"{name} lesson 数应为 {expected_counts[name]}，实际为 {len(lessons)}"
            )
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = sorted(lesson_sets[left] & lesson_sets[right])
        if overlap:
            raise RuntimeError(f"{left}/{right} lesson 泄漏: {overlap}")
    expert_lessons = _lesson_ids(ROOT / TEST_EXPERT_DIR)
    if expert_lessons != lesson_sets["test"]:
        raise RuntimeError("test data 与 test expert_data 的 lesson 集合不一致")

    split_manifest_path = ROOT / Path(contract["split_manifest"])
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    actual_manifest_sha256 = _file_sha256(split_manifest_path)
    declared_manifest_sha256 = contract.get("split_manifest_sha256")
    if declared_manifest_sha256 != actual_manifest_sha256:
        raise RuntimeError(
            "frozen contract split_manifest_sha256 does not match the active manifest: "
            f"{declared_manifest_sha256} != {actual_manifest_sha256}"
        )
    for field in ("data_variant", "rewritten_data_sha256", "rewrite_run_fingerprint"):
        if contract.get(field) != split_manifest.get(field):
            raise RuntimeError(
                f"frozen contract {field} does not match the active split manifest: "
                f"{contract.get(field)!r} != {split_manifest.get(field)!r}"
            )
    manifest_sets = {
        name: {
            str(row["lesson_id"])
            for row in split_manifest["lessons"]
            if row["split"] == name
        }
        for name in directories
    }
    for name in directories:
        if lesson_sets[name] != manifest_sets[name]:
            raise RuntimeError(f"{name} 目录与 split_manifest 不一致")

    split_stats: dict[str, Any] = {}
    for name, directory in directories.items():
        raw_records = 0
        for path in sorted(directory.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise RuntimeError(f"{path} 顶层必须为列表")
            raw_records += len(payload)
        eligible = load_sft_samples(directory)
        labels: list[int] = []
        for sample in eligible:
            try:
                labels.append(action_to_label(sample["action"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(f"{name} 存在非法 action: {exc}") from exc
        if not eligible:
            raise RuntimeError(f"{name} 没有可用 SFT 样本")
        split_stats[name] = {
            "lesson_count": len(lesson_sets[name]),
            "raw_record_count": raw_records,
            "eligible_sample_count": len(eligible),
            "excluded_record_count": raw_records - len(eligible),
            "action_class_count": len(set(labels)),
            "action_classes": sorted(set(labels)),
        }
    return {
        "split_manifest": str(split_manifest_path.relative_to(ROOT)),
        "split_manifest_sha256": actual_manifest_sha256,
        "data_variant": split_manifest["data_variant"],
        "rewritten_data_sha256": split_manifest["rewritten_data_sha256"],
        "rewrite_run_fingerprint": split_manifest["rewrite_run_fingerprint"],
        "lesson_overlap": [],
        "splits": split_stats,
    }


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() or None


def _load_env_file(path: Path = ROOT / ".env") -> None:
    """Load simple KEY=VALUE entries without adding an undeclared dependency."""

    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_manifest(seed: int, configs: dict[int, sft.StageConfig]) -> dict[str, Any]:
    stages = {str(stage): _serialize_config(config) for stage, config in configs.items()}
    frozen_contract = load_frozen_contract()
    frozen_contract_path = ROOT / CONTRACT_PATH
    objective_contract = {
        "baseline_id": BASELINE_ID,
        "display_name": DISPLAY_NAME,
        "architecture": "RationaleDualHeadLLM",
        "training_signal": [
            "teacher_forced_rationale_lm",
            "canonical_action_template_mle",
            "31_way_action_cross_entropy",
        ],
        "disabled": [
            "inverse_q_td_or_iq_learn",
            "explicit_lm_policy_consistency",
            "self_generated_rationale_policy_training",
            "wrong_prefix_recovery",
            "q_value_reranking_semantics",
        ],
        "selector": "policy_logit_candidate_rerank",
    }
    data_evidence = analyze_data_contract()
    train_samples = data_evidence["splits"]["train"]["eligible_sample_count"]
    planned_steps = {
        str(stage): (
            math.ceil(
                math.ceil(train_samples / config.batch_size)
                / config.gradient_accumulation_steps
            )
            * config.epochs
        )
        for stage, config in configs.items()
    }
    manifest = {
        "schema_version": "sft-rationale-training-run-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "formal_seeds": list(FORMAL_SEEDS),
        "frozen_contract": str(CONTRACT_PATH),
        "frozen_contract_sha256": _file_sha256(frozen_contract_path),
        "method_contract": frozen_contract,
        "contract": objective_contract,
        "stages": stages,
        "total_epochs": sum(config.epochs for config in configs.values()),
        "train_data_dir": str(TRAIN_DATA_DIR),
        "validation_data_dir": str(VALIDATION_DATA_DIR),
        "train_data_sha256": _tree_sha256(ROOT / TRAIN_DATA_DIR),
        "validation_data_sha256": _tree_sha256(ROOT / VALIDATION_DATA_DIR),
        "data_evidence": data_evidence,
        "planned_optimizer_steps_by_stage": planned_steps,
        "planned_optimizer_steps_total": sum(planned_steps.values()),
        "split_manifest": frozen_contract["data_contract"]["split_manifest"],
        "final_checkpoint": str(configs[3].output_dir / "final"),
        "trajectory_dir": str(trajectory_root(seed)),
        "git_commit": _git_commit(),
    }
    manifest["contract_sha256"] = _sha256_json(
        {
            "frozen_contract_sha256": manifest["frozen_contract_sha256"],
            "stages": stages,
            "seed": seed,
            "train_data_sha256": manifest["train_data_sha256"],
            "validation_data_sha256": manifest["validation_data_sha256"],
        }
    )
    return manifest


def write_manifest(seed: int, configs: dict[int, sft.StageConfig]) -> dict[str, Any]:
    manifest = build_manifest(seed, configs)
    root = checkpoint_root(seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def _stage_is_complete(config: sft.StageConfig, contract_sha256: str) -> bool:
    final = config.output_dir / "final"
    validation = final / "generation_validation.json"
    matched_meta_path = final / "matched_stage_meta.json"
    if not (
        (final / "meta.json").is_file()
        and validation.is_file()
        and matched_meta_path.is_file()
    ):
        return False
    payload = json.loads(validation.read_text(encoding="utf-8"))
    matched_meta = json.loads(matched_meta_path.read_text(encoding="utf-8"))
    return bool(
        payload.get("passed", False)
        and matched_meta.get("baseline_id") == BASELINE_ID
        and matched_meta.get("contract_sha256") == contract_sha256
        and matched_meta.get("stage_config") == _serialize_config(config)
    )


def preflight(
    seed: int,
    *,
    device: str | None,
    local_only: bool,
    require_cuda: bool,
    check_model: bool,
) -> dict[str, Any]:
    """Audit every condition that can be checked safely before training."""

    configs = build_stage_configs(seed, device=device, local_only=local_only)
    manifest = build_manifest(seed, configs)
    issues: list[str] = []

    import torch

    cuda = {
        "available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "devices": [],
    }
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            cuda["devices"].append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                }
            )
    if require_cuda and not cuda["available"]:
        issues.append("CUDA required but unavailable")

    model_check: dict[str, Any] = {"requested": check_model, "passed": None}
    if check_model:
        try:
            from transformers import AutoConfig, AutoTokenizer

            model_id = configs[1].model
            model_config = AutoConfig.from_pretrained(
                model_id,
                trust_remote_code=True,
                local_files_only=local_only,
            )
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True,
                local_files_only=local_only,
            )
            model_check.update(
                {
                    "passed": True,
                    "model": model_id,
                    "model_type": getattr(model_config, "model_type", None),
                    "tokenizer_size": len(tokenizer),
                }
            )
        except Exception as exc:  # library-specific cache and configuration errors
            model_check.update({"passed": False, "error": f"{type(exc).__name__}: {exc}"})
            issues.append("base model config/tokenizer check failed")

    output_status: dict[str, str] = {}
    for stage, config in configs.items():
        if _stage_is_complete(config, manifest["contract_sha256"]):
            output_status[str(stage)] = "completed_same_contract"
        elif config.output_dir.is_dir() and any(config.output_dir.iterdir()):
            output_status[str(stage)] = "nonempty_unaccepted"
            issues.append(f"stage{stage} output directory is nonempty and unaccepted")
        else:
            output_status[str(stage)] = "ready"

    report = {
        "schema_version": "sft-rationale-preflight-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "baseline_id": BASELINE_ID,
        "display_name": DISPLAY_NAME,
        "seed": seed,
        "ready": not issues,
        "issues": issues,
        "frozen_contract": str(CONTRACT_PATH),
        "frozen_contract_sha256": manifest["frozen_contract_sha256"],
        "run_contract_sha256": manifest["contract_sha256"],
        "data_evidence": manifest["data_evidence"],
        "planned_optimizer_steps_by_stage": manifest["planned_optimizer_steps_by_stage"],
        "planned_optimizer_steps_total": manifest["planned_optimizer_steps_total"],
        "cuda": cuda,
        "model_check": model_check,
        "output_status": output_status,
    }
    output_dir = ROOT / PREFLIGHT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"preflight_seed{seed}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if issues:
        raise RuntimeError(f"preflight failed: {issues}; report={output}")
    return report


def train(seed: int, stages: list[int], *, device: str | None, local_only: bool) -> None:
    configs = build_stage_configs(seed, device=device, local_only=local_only)
    preflight(
        seed,
        device=device,
        local_only=local_only,
        require_cuda=device is not None and device.startswith("cuda"),
        check_model=True,
    )
    manifest = write_manifest(seed, configs)
    for stage in stages:
        config = configs[stage]
        if _stage_is_complete(config, manifest["contract_sha256"]):
            print(f"skip completed {DISPLAY_NAME} seed={seed} stage={stage}")
            continue
        if stage > 1 and not _stage_is_complete(
            configs[stage - 1], manifest["contract_sha256"]
        ):
            raise RuntimeError(
                f"stage{stage} 需要先完成同一契约的 stage{stage - 1}"
            )
        if config.output_dir.is_dir() and any(config.output_dir.iterdir()):
            raise RuntimeError(
                f"发现未通过契约验收的非空目录 {config.output_dir}；"
                "请先人工审计并归档，程序不会覆盖。"
            )
        final = sft.run_training(config, training_stage=stage)
        stage_meta = {
            "baseline_id": BASELINE_ID,
            "display_name": DISPLAY_NAME,
            "seed": seed,
            "stage": stage,
            "contract_sha256": manifest["contract_sha256"],
            "stage_config": _serialize_config(config),
        }
        (final / "matched_stage_meta.json").write_text(
            json.dumps(stage_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    final_checkpoint = configs[3].output_dir / "final"
    if _stage_is_complete(configs[3], manifest["contract_sha256"]):
        baseline_meta = {
            "baseline_id": BASELINE_ID,
            "display_name": DISPLAY_NAME,
            "seed": seed,
            "contract_sha256": manifest["contract_sha256"],
            "objective_contract": manifest["contract"],
            "training_manifest": str(checkpoint_root(seed) / "training_manifest.json"),
        }
        (final_checkpoint / "baseline_meta.json").write_text(
            json.dumps(baseline_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def validate_final_checkpoint(seed: int) -> dict[str, Any]:
    final = checkpoint_root(seed) / "stage3" / "final"
    required = (
        "meta.json",
        "rationale_dual_head.pt",
        "generation_validation.json",
        "matched_stage_meta.json",
        "baseline_meta.json",
    )
    missing = [name for name in required if not (final / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{final} 缺少 {missing}")
    meta = json.loads((final / "baseline_meta.json").read_text(encoding="utf-8"))
    if meta.get("baseline_id") != BASELINE_ID or meta.get("seed") != seed:
        raise RuntimeError("baseline_meta 与请求的 baseline/seed 不一致")
    if "q_value_reranking_semantics" not in meta["objective_contract"]["disabled"]:
        raise RuntimeError("checkpoint 未声明关闭 Q-value 语义")
    manifest_path = checkpoint_root(seed) / "training_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少训练 manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frozen_contract_path = ROOT / CONTRACT_PATH
    if manifest.get("frozen_contract_sha256") != _file_sha256(frozen_contract_path):
        raise RuntimeError("training_manifest 与当前冻结静态契约不一致")
    stage_meta = json.loads((final / "matched_stage_meta.json").read_text(encoding="utf-8"))
    contract_hash = manifest.get("contract_sha256")
    if not contract_hash or meta.get("contract_sha256") != contract_hash:
        raise RuntimeError("baseline_meta 与 training_manifest 契约哈希不一致")
    if stage_meta.get("contract_sha256") != contract_hash or stage_meta.get("stage") != 3:
        raise RuntimeError("stage3 metadata 与训练契约不一致")
    stage_config = stage_meta.get("stage_config", {})
    for field, expected in FORBIDDEN_OBJECTIVES.items():
        if stage_config.get(field) != expected:
            raise RuntimeError(f"最终 checkpoint 违反约束：{field} != {expected}")
    if stage_config.get("policy_teacher_ratio") != 1.0:
        raise RuntimeError("最终 checkpoint 不是纯 teacher-rationale 监督")
    if manifest.get("total_epochs") != 6 or set(manifest.get("stages", {})) != {"1", "2", "3"}:
        raise RuntimeError("训练 manifest 不满足三阶段六 epoch 匹配预算")
    validation = json.loads((final / "generation_validation.json").read_text(encoding="utf-8"))
    if not validation.get("passed", False):
        raise RuntimeError("checkpoint 未通过自由生成格式门")
    return meta


def rollout(seed: int, *, force_restart: bool, local_only: bool) -> None:
    validate_final_checkpoint(seed)
    _load_env_file()
    inference_rd.CHECKPOINT = checkpoint_root(seed) / "stage3" / "final"
    inference_rd.SYSTEM_ID = BASELINE_ID
    inference_rd.RUN_SEED = seed
    inference_rd.POLICY_SCORE_SEMANTICS = "supervised_policy_logit"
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
    inference_rd.GENERATION_MODE = "candidate_rerank"
    inference_rd.EXPERT_DATA_DIR = TEST_EXPERT_DIR
    inference_rd.DATA_DIR = TEST_DATA_DIR
    inference_rd.TRAJ_DIR = trajectory_root(seed)
    inference_rd.RESUME_CHECKPOINT_DIR = inference_rd.TRAJ_DIR / ".checkpoints"
    inference_rd.RESUME = True
    inference_rd.FORCE_RESTART = force_restart
    inference_rd.LOCAL_ONLY = local_only
    inference_rd.main()


def audit_trajectories(seed: int) -> dict[str, Any]:
    expected = {path.stem.split("_")[0] for path in TEST_EXPERT_DIR.glob("*.json")}
    directory = trajectory_root(seed)
    files = sorted(directory.glob("*.json"))
    observed: set[str] = set()
    usable_turns = 0
    reasons: list[str] = []
    for path in files:
        trajectory = json.loads(path.read_text(encoding="utf-8"))
        observed.add(str(trajectory.get("lesson_id") or path.stem.split("_")[0]))
        if trajectory.get("system_id") != BASELINE_ID:
            reasons.append(f"{path.name}: wrong_system_id")
        if trajectory.get("model_seed") != seed:
            reasons.append(f"{path.name}: wrong_seed")
        if trajectory.get("config", {}).get("policy_score_semantics") != "supervised_policy_logit":
            reasons.append(f"{path.name}: wrong_policy_score_semantics")
        for record in trajectory.get("turn_records", []):
            action = record.get("selected_action")
            if action == ["END"]:
                continue
            if not isinstance(record.get("state"), dict):
                reasons.append(f"{path.name}: missing_state")
                continue
            if not str(record.get("rationale") or "").strip():
                reasons.append(f"{path.name}: missing_rationale")
                continue
            if not action:
                reasons.append(f"{path.name}: missing_action")
                continue
            probabilities = record.get("policy_probabilities")
            if not isinstance(probabilities, list) or len(probabilities) != 31:
                reasons.append(f"{path.name}: invalid_policy_probabilities")
                continue
            usable_turns += 1
    missing_lessons = sorted(expected - observed)
    if missing_lessons:
        reasons.append(f"missing_lessons:{','.join(missing_lessons)}")
    report = {
        "baseline_id": BASELINE_ID,
        "seed": seed,
        "checkpoint_valid": False,
        "trajectory_dir": str(directory),
        "expected_lessons": len(expected),
        "observed_lessons": len(observed),
        "file_count": len(files),
        "usable_turns": usable_turns,
        "g3_eligible": not reasons and observed == expected and usable_turns > 0,
        "reasons": sorted(set(reasons)),
    }
    try:
        validate_final_checkpoint(seed)
        report["checkpoint_valid"] = True
    except (FileNotFoundError, RuntimeError) as exc:
        report["reasons"].append(f"checkpoint:{exc}")
        report["g3_eligible"] = False
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    output = ARTIFACT_DIR / f"audit_seed{seed}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def validate_matched_laiql_comparator() -> dict[str, Any]:
    """Reject G1/G2/G3 pairing with legacy, non-matched LA-IQL runs."""

    contract = load_frozen_contract()
    expected_group = contract["comparison_group_id"]
    expected_contract_hash = _file_sha256(ROOT / CONTRACT_PATH)
    accepted: list[dict[str, Any]] = []
    for seed in FORMAL_SEEDS:
        marker = (
            ROOT
            / MATCHED_LAIQL_CHECKPOINT_PARENT
            / f"laiql_matched_seed{seed}"
            / "comparison_contract.json"
        )
        if not marker.is_file():
            raise FileNotFoundError(
                f"缺少 seed={seed} 的 matched LA-IQL marker: {marker}；"
                "旧 checkpoints/sft_stage3_3 不满足本比较契约"
            )
        payload = json.loads(marker.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") != "laiql-matched-comparator-v1"
            or payload.get("comparison_group_id") != expected_group
            or payload.get("sft_rationale_contract_sha256") != expected_contract_hash
            or payload.get("seed") != seed
        ):
            raise RuntimeError(f"matched LA-IQL marker 不符合冻结比较契约: {marker}")
        trajectory_dir = ROOT / MATCHED_LAIQL_TRAJECTORY_PARENT / f"seed{seed}"
        if not trajectory_dir.is_dir() or not any(trajectory_dir.glob("*.json")):
            raise FileNotFoundError(f"缺少 matched LA-IQL seed={seed} 正式轨迹: {trajectory_dir}")
        accepted.append({"seed": seed, "marker": str(marker), "trajectory_dir": str(trajectory_dir)})
    report = {"comparison_group_id": expected_group, "accepted": accepted}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def show_config(seed: int, *, local_only: bool) -> None:
    configs = build_stage_configs(seed, local_only=local_only)
    manifest = build_manifest(seed, configs)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="运行匹配的三阶段监督训练")
    train_parser.add_argument("--seed", type=int, choices=FORMAL_SEEDS, required=True)
    train_parser.add_argument("--stage", choices=("1", "2", "3", "all"), default="all")
    train_parser.add_argument("--device", default=None)
    train_parser.add_argument("--local-only", action="store_true")

    rollout_parser = subparsers.add_parser("rollout", help="生成 formal_100 G3-ready 轨迹")
    rollout_parser.add_argument("--seed", type=int, choices=FORMAL_SEEDS, required=True)
    rollout_parser.add_argument("--force-restart", action="store_true")
    rollout_parser.add_argument("--local-only", action="store_true")

    audit_parser = subparsers.add_parser("audit", help="审计 checkpoint 与 G3 轨迹契约")
    audit_parser.add_argument("--seed", type=int, choices=FORMAL_SEEDS, required=True)

    config_parser = subparsers.add_parser("show-config", help="打印冻结配置而不训练")
    config_parser.add_argument("--seed", type=int, choices=FORMAL_SEEDS, required=True)
    config_parser.add_argument("--local-only", action="store_true")

    preflight_parser = subparsers.add_parser("preflight", help="执行训练前冻结契约与环境审计")
    preflight_parser.add_argument("--seed", type=int, choices=FORMAL_SEEDS, required=True)
    preflight_parser.add_argument("--device", default=None)
    preflight_parser.add_argument("--local-only", action="store_true")
    preflight_parser.add_argument("--require-cuda", action="store_true")
    preflight_parser.add_argument("--check-model", action="store_true")

    subparsers.add_parser(
        "check-comparator",
        help="验证三种子 matched LA-IQL 对照，拒绝误用旧 checkpoint/轨迹",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        stages = [1, 2, 3] if args.stage == "all" else [int(args.stage)]
        train(args.seed, stages, device=args.device, local_only=args.local_only)
    elif args.command == "rollout":
        rollout(args.seed, force_restart=args.force_restart, local_only=args.local_only)
    elif args.command == "audit":
        audit_trajectories(args.seed)
    elif args.command == "show-config":
        show_config(args.seed, local_only=args.local_only)
    elif args.command == "preflight":
        preflight(
            args.seed,
            device=args.device,
            local_only=args.local_only,
            require_cuda=args.require_cuda,
            check_model=args.check_model,
        )
    elif args.command == "check-comparator":
        validate_matched_laiql_comparator()
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
