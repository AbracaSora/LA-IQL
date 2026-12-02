"""监督微调（SFT）：Rationale 切片双头 — LM 生成 + policy 分类。"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from iqlearning.data import (
    ACTION_END,
    ACTION_START,
    RATIONALE_END,
    RATIONALE_START,
    SFT_SPECIAL_TOKENS,
    SFTDataset,
    action_consistency_loss,
    build_rationale_mask,
    collate_sft_batch,
    lm_action_class_logits_from_lm_head,
    load_sft_samples,
    parse_sft_completion,
)
from iqlearning.checkpoint import (
    merge_lora_into_backbone,
    save_checkpoint,
    save_epoch_checkpoint as _save_epoch_checkpoint,
)
from iqlearning.model import (
    freeze_rationale_backbone,
    get_penultimate_hidden,
    load_rationale_checkpoint,
    load_rationale_dual_head,
)
from iqlearning.sft_utils import (
    GenerationValidityMetrics,
    consistency_accuracy,
    evaluate_generation_validity,
    extract_prompt_batch,
    has_repeated_token_pattern,
    policy_accuracy,
    token_accuracy,
)
from iqlearning.train_log import TrainLogger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORMAL_SPLIT_MANIFEST = PROJECT_ROOT / "artifacts" / "g1_formal" / "split_manifest.json"
DATA_PROVENANCE_FILE = "training_data_provenance.json"

# 切换训练阶段时只修改这一项。其余训练参数全部由 STAGE_CONFIGS 自动派生。
TRAINING_STAGE = 1

def save_epoch_checkpoint(*args, **kwargs):
    """Backward-compatible checkpoint helper using the current stage value.

    Dedicated baselines should call :func:`run_training`, which passes its
    explicit stage identifier directly and therefore does not depend on this
    mutable module-level compatibility setting.
    """

    return _save_epoch_checkpoint(
        *args,
        training_stage=TRAINING_STAGE,
        **kwargs,
    )


@dataclass(frozen=True)
class StageConfig:
    """一个阶段的完整、不可变训练配置，避免切 stage 时遗留旧参数。"""

    name: str
    data_dir: Path
    validation_data_dir: Path | None
    model: str
    output_dir: Path
    init_checkpoint: Path | None
    train_backbone: str
    epochs: int
    batch_size: int
    gradient_accumulation_steps: int
    max_length: int
    val_ratio: float
    seed: int
    device: str | None
    local_only: bool
    lr: float
    grad_clip: float
    policy_loss_weight: float
    consistency_loss_weight: float
    lm_action_class_loss_weight: float
    td_loss_weight: float
    td_gamma: float
    action_token_loss_weight: float
    structure_token_loss_weight: float
    rationale_end_token_loss_weight: float
    action_boundary_token_loss_weight: float
    policy_teacher_ratio: float
    policy_self_gen_ratio: float
    policy_gen_max_new_tokens: int
    policy_gen_temperature: float
    policy_gen_detach_backbone: bool
    recovery_loss_weight: float
    recovery_error_token_ratio: float
    recovery_step_ratio: float
    generation_eval_samples: int
    generation_eval_max_new_tokens: int
    generation_valid_rate_threshold: float


_COMMON_STAGE_ARGS = dict(
    data_dir=Path("artifacts/g1_formal/splits/train/data"),
    validation_data_dir=Path("artifacts/g1_formal/splits/validation/data"),
    model="Qwen/Qwen3.5-0.8B",
    # 8 GiB GPUs cannot safely hold physical batch 4 with the 248k-token LM
    # logits.  Micro-batch 1 x accumulation 4 preserves the frozen effective
    # batch and optimizer-step budget while reducing peak activation memory.
    batch_size=1,
    gradient_accumulation_steps=4,
    max_length=512,
    val_ratio=0.0,
    seed=42,
    device=None,
    local_only=False,
    grad_clip=1.0,
    policy_gen_max_new_tokens=256,
    policy_gen_temperature=0.0,
    generation_eval_samples=50,
    generation_eval_max_new_tokens=160,
    generation_valid_rate_threshold=0.95,
)

STAGE_CONFIGS: dict[int, StageConfig] = {
    # Stage 1 是结构合法性预训练。LoRA 使 backbone 能学习四个新增结构 token 的
    # 上下文语法；仅训练 lm_head 无法充分改变生成轨迹。
    1: StageConfig(
        name="结构合法性预训练（LoRA + LM action 约束）",
        output_dir=Path("checkpoints/sft_stage1"),
        init_checkpoint=None,
        train_backbone="lora",
        epochs=2,
        lr=1e-4,
        policy_loss_weight=0.25,
        consistency_loss_weight=0.0,
        lm_action_class_loss_weight=1.0,
        td_loss_weight=0.0,
        td_gamma=0.99,
        action_token_loss_weight=8.0,
        structure_token_loss_weight=10.0,
        rationale_end_token_loss_weight=50.0,
        action_boundary_token_loss_weight=30.0,
        policy_teacher_ratio=1.0,
        policy_self_gen_ratio=0.0,
        policy_gen_detach_backbone=True,
        recovery_loss_weight=0.5,
        recovery_error_token_ratio=0.5,
        recovery_step_ratio=0.5,
        **_COMMON_STAGE_ARGS,
    ),
    # Stage 2 从 stage1/final 自动续训，转向 LM 与 policy 的联合优化。
    2: StageConfig(
        name="联合微调（从 stage1 自动续训）",
        output_dir=Path("checkpoints/sft_stage2"),
        init_checkpoint=Path("checkpoints/sft_stage1/final"),
        train_backbone="lora",
        epochs=2,
        lr=1e-4,
        policy_loss_weight=1.0,
        consistency_loss_weight=0.1,
        lm_action_class_loss_weight=0.5,
        td_loss_weight=0.0,
        td_gamma=0.99,
        action_token_loss_weight=5.0,
        structure_token_loss_weight=8.0,
        rationale_end_token_loss_weight=30.0,
        action_boundary_token_loss_weight=20.0,
        policy_teacher_ratio=0.8,
        policy_self_gen_ratio=0.2,
        policy_gen_detach_backbone=False,
        recovery_loss_weight=0.5,
        recovery_error_token_ratio=0.5,
        recovery_step_ratio=0.5,
        **_COMMON_STAGE_ARGS,
    ),
    # 兼容现有 stage3_3 checkpoint 命名；作为进一步联合微调阶段。
    3: StageConfig(
        name="联合微调强化 + TD（从 stage2 自动续训）",
        output_dir=Path("checkpoints/sft_stage3_3"),
        init_checkpoint=Path("checkpoints/sft_stage2/final"),
        train_backbone="lora",
        epochs=2,
        lr=5e-5,
        policy_loss_weight=1.0,
        consistency_loss_weight=0.1,
        lm_action_class_loss_weight=0.5,
        td_loss_weight=0.05,
        td_gamma=0.99,
        action_token_loss_weight=5.0,
        structure_token_loss_weight=8.0,
        rationale_end_token_loss_weight=30.0,
        action_boundary_token_loss_weight=20.0,
        policy_teacher_ratio=0.6,
        policy_self_gen_ratio=0.4,
        policy_gen_detach_backbone=False,
        recovery_loss_weight=0.75,
        recovery_error_token_ratio=0.5,
        recovery_step_ratio=0.5,
        **_COMMON_STAGE_ARGS,
    ),
    # 收拢原 train_rationale_closure_stage4.py 中散落的覆盖项。
    4: StageConfig(
        name="结构闭合强化 + TD（从 stage3_3 自动续训）",
        output_dir=Path("checkpoints/sft_stage4_closure"),
        init_checkpoint=Path("checkpoints/sft_stage3_3/final"),
        train_backbone="lora",
        epochs=2,
        lr=5e-5,
        policy_loss_weight=1.0,
        consistency_loss_weight=0.0,
        lm_action_class_loss_weight=1.0,
        td_loss_weight=0.1,
        td_gamma=0.99,
        action_token_loss_weight=3.0,
        structure_token_loss_weight=5.0,
        rationale_end_token_loss_weight=50.0,
        action_boundary_token_loss_weight=20.0,
        policy_teacher_ratio=0.9,
        policy_self_gen_ratio=0.1,
        policy_gen_detach_backbone=False,
        recovery_loss_weight=0.5,
        recovery_error_token_ratio=0.5,
        recovery_step_ratio=0.5,
        **(
            _COMMON_STAGE_ARGS
            | {
                "data_dir": Path("artifacts/g1_formal/splits/train/data"),
                "device": "cuda",
            }
        ),
    ),
}


def get_stage_config(stage: int) -> StageConfig:
    try:
        return STAGE_CONFIGS[stage]
    except KeyError as exc:
        supported = ", ".join(map(str, sorted(STAGE_CONFIGS)))
        raise ValueError(f"未知 TRAINING_STAGE={stage}；支持的 stage：{supported}") from exc

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
# 目标模块名以 Qwen 系列（Llama 风格）注意力/MLP 投影层命名为准，如换 backbone 需要相应调整
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# 只训练四个新增结构 token 在 input embedding 与 LM head 中对应的行；
# 不再以 1e-4 全量更新 2.5 亿参数的 lm_head，避免破坏预训练语言分布。
LORA_MODULES_TO_SAVE: list[str] = []


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_training_data_provenance(
    config: StageConfig, *, training_stage: int
) -> dict[str, object]:
    """Freeze the active formal data identity into every final checkpoint."""

    manifest = json.loads(FORMAL_SPLIT_MANIFEST.read_text(encoding="utf-8"))
    return {
        "schema_version": "training-data-provenance-v1",
        "training_stage": training_stage,
        "train_data": str(config.data_dir).replace("\\", "/"),
        "validation_data": (
            str(config.validation_data_dir).replace("\\", "/")
            if config.validation_data_dir is not None
            else None
        ),
        "split_manifest": str(FORMAL_SPLIT_MANIFEST.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "split_manifest_sha256": _file_sha256(FORMAL_SPLIT_MANIFEST),
        "split_version": manifest.get("split_version"),
        "data_variant": manifest.get("data_variant"),
        "rewritten_data_sha256": manifest.get("rewritten_data_sha256"),
        "rewrite_run_fingerprint": manifest.get("rewrite_run_fingerprint"),
    }


def validate_checkpoint_data_provenance(
    checkpoint: Path, expected: dict[str, object]
) -> None:
    path = checkpoint / DATA_PROVENANCE_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"previous checkpoint is missing {DATA_PROVENANCE_FILE}: {checkpoint}. "
            "It predates the DeepSeek rationale rewrite and cannot be continued; retrain from stage1."
        )
    actual = json.loads(path.read_text(encoding="utf-8"))
    for field in (
        "split_manifest_sha256",
        "split_version",
        "data_variant",
        "rewritten_data_sha256",
        "rewrite_run_fingerprint",
    ):
        if actual.get(field) != expected.get(field):
            raise RuntimeError(
                f"checkpoint data provenance mismatch for {field}: "
                f"{actual.get(field)!r} != {expected.get(field)!r}. Retrain from stage1."
            )

# policy head 的输入来源：每个 step 按阶段 profile 中的两个概率二选一：
# - POLICY_TEACHER_RATIO：使用数据集中真实 explanation 的隐藏态（teacher forcing）；
# - POLICY_SELF_GEN_RATIO：使用当前模型自回归生成的 rationale 隐藏态。
# 两个概率必须都在 [0, 1] 内且总和为 1。默认值保持原有的全自生成行为。
# 自生成无 Rationale tag 时回退到标注 rationale。
def validate_policy_source_probabilities(
    teacher_ratio: float,
    self_gen_ratio: float,
) -> None:
    """校验真实/生成 rationale 的采样概率。"""
    if not 0.0 <= teacher_ratio <= 1.0:
        raise ValueError(
            f"POLICY_TEACHER_RATIO 必须在 [0, 1] 内，当前为 {teacher_ratio}"
        )
    if not 0.0 <= self_gen_ratio <= 1.0:
        raise ValueError(
            f"POLICY_SELF_GEN_RATIO 必须在 [0, 1] 内，当前为 {self_gen_ratio}"
        )
    if abs(teacher_ratio + self_gen_ratio - 1.0) > 1e-6:
        raise ValueError(
            "POLICY_TEACHER_RATIO 与 POLICY_SELF_GEN_RATIO 的总和必须为 1，"
            f"当前为 {teacher_ratio + self_gen_ratio}"
        )


def should_use_self_generated_policy(
    teacher_ratio: float,
    self_gen_ratio: float,
) -> bool:
    """按配置概率决定当前 step 是否用自回归生成的 rationale。"""
    validate_policy_source_probabilities(teacher_ratio, self_gen_ratio)
    if self_gen_ratio <= 0:
        return False
    if teacher_ratio <= 0:
        return True
    return torch.rand(()).item() < self_gen_ratio


def sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    *,
    tokenizer=None,
    action_weight: float = 1.0,
    structure_weight: float = 1.0,
    rationale_end_weight: float = 1.0,
    action_boundary_weight: float = 1.0,
) -> torch.Tensor:
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = labels[..., 1:].contiguous()
    valid = shift_labels != -100
    if valid.sum() == 0:
        return shift_logits.sum() * 0.0

    token_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)
    weights = torch.ones_like(token_loss)

    if input_ids is not None and tokenizer is not None:
        structure_ids = [
            tokenizer.convert_tokens_to_ids(token)
            for token in SFT_SPECIAL_TOKENS
        ]
        shifted_ids = input_ids[..., 1:]
        structure_mask = torch.zeros_like(valid)
        for token_id in structure_ids:
            structure_mask |= shifted_ids.eq(token_id)

        action_start_id = tokenizer.convert_tokens_to_ids(ACTION_START)
        action_end_id = tokenizer.convert_tokens_to_ids(ACTION_END)
        for row in range(input_ids.size(0)):
            in_action = False
            for pos in range(1, input_ids.size(1)):
                token_id = int(input_ids[row, pos].item())
                if token_id == action_start_id:
                    in_action = True
                    continue
                if token_id == action_end_id:
                    in_action = False
                    continue
                if in_action and bool(valid[row, pos - 1]):
                    weights[row, pos - 1] = action_weight

        weights = torch.where(
            structure_mask & valid,
            torch.full_like(weights, structure_weight),
            weights,
        )
        rationale_end_id = tokenizer.convert_tokens_to_ids(RATIONALE_END)
        rationale_end_mask = shifted_ids.eq(rationale_end_id) & valid
        weights = torch.where(
            rationale_end_mask,
            torch.full_like(weights, rationale_end_weight),
            weights,
        )
        action_boundary_mask = (
            shifted_ids.eq(action_start_id) | shifted_ids.eq(action_end_id)
        ) & valid
        weights = torch.where(
            action_boundary_mask,
            torch.full_like(weights, action_boundary_weight),
            weights,
        )

    weighted_valid = weights * valid.to(weights.dtype)
    return (token_loss * weighted_valid).sum() / weighted_valid.sum().clamp_min(1.0)


def validate_stage_config(config: StageConfig) -> None:
    validate_policy_source_probabilities(
        config.policy_teacher_ratio,
        config.policy_self_gen_ratio,
    )
    for name, value in (
        ("recovery_error_token_ratio", config.recovery_error_token_ratio),
        ("recovery_step_ratio", config.recovery_step_ratio),
        ("generation_valid_rate_threshold", config.generation_valid_rate_threshold),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} 必须在 [0, 1] 内，当前为 {value}")
    if config.recovery_loss_weight < 0:
        raise ValueError("recovery_loss_weight 不能小于 0")
    if config.td_loss_weight < 0:
        raise ValueError("td_loss_weight 不能小于 0")
    if not 0.0 <= config.td_gamma <= 1.0:
        raise ValueError(f"td_gamma 必须在 [0, 1] 内，当前为 {config.td_gamma}")
    if config.generation_eval_samples <= 0:
        raise ValueError("generation_eval_samples 必须大于 0")
    if config.generation_eval_max_new_tokens <= 0:
        raise ValueError("generation_eval_max_new_tokens 必须大于 0")
    if (
        not isinstance(config.gradient_accumulation_steps, int)
        or config.gradient_accumulation_steps <= 0
    ):
        raise ValueError("gradient_accumulation_steps 必须为正整数")
    if config.validation_data_dir is not None and config.val_ratio != 0:
        raise ValueError("使用显式 validation_data_dir 时 val_ratio 必须为 0")


@torch.no_grad()
def build_self_error_recovery_inputs(
    lm_logits: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    rationale_mask: torch.Tensor,
    *,
    tokenizer,
    error_token_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """把模型在 teacher-forcing 下真实犯错的 token 写回前缀，供二次前向学习恢复。

    对位置 ``p`` 的错误预测来自 ``logits[p-1]``。将该错误写入 ``input_ids[p]`` 后，
    原始 labels 保持不变，因此模型必须从自己的错误 token 继续预测正确后缀，而不再
    只见到完全正确的 gold prefix。结构边界本身不被替换。
    """
    if not 0.0 <= error_token_ratio <= 1.0:
        raise ValueError(f"error_token_ratio 必须在 [0, 1] 内，当前为 {error_token_ratio}")
    if input_ids.size(1) < 2 or error_token_ratio <= 0:
        return input_ids, labels, 0

    predicted = lm_logits[:, :-1].argmax(dim=-1)
    original = input_ids[:, 1:]
    supervised = labels[:, 1:] != -100
    completion_content = supervised.clone()
    for token in SFT_SPECIAL_TOKENS:
        token_id = tokenizer.convert_tokens_to_ids(token)
        completion_content &= original.ne(token_id)
    if tokenizer.eos_token_id is not None:
        completion_content &= original.ne(tokenizer.eos_token_id)

    # 参数保留并显式校验 shape，防止 collate 时错位；恢复范围同时覆盖 rationale
    # 与 Action 内容，使错误动作前缀也能回到 </Action> canonical 轨迹。
    if rationale_mask.shape != input_ids.shape:
        raise ValueError("rationale_mask 与 input_ids shape 必须一致")

    model_errors = predicted.ne(original)
    candidates = completion_content & model_errors
    selected = candidates & (torch.rand_like(original, dtype=torch.float) < error_token_ratio)

    # 只要 batch 中存在模型错误，就至少提供一个恢复样本，避免小 batch 下长期抽空。
    if candidates.any() and not selected.any():
        first = candidates.nonzero(as_tuple=False)[0]
        selected[first[0], first[1]] = True

    corrupted = input_ids.clone()
    corrupted_tail = corrupted[:, 1:]
    corrupted_tail[selected] = predicted[selected]
    recovery_labels = labels.clone()
    for row in range(selected.size(0)):
        positions = selected[row].nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            recovery_labels[row].fill_(-100)
            continue
        # selected 的索引 j 对应原序列 p=j+1；错误 token 从位置 p+1 的预测开始
        # 影响后缀，因此只监督该点之后直到 EOS 的恢复轨迹，避免重复计算前缀 loss。
        first_corrupted_position = int(positions[0].item()) + 1
        recovery_labels[row, : first_corrupted_position + 1] = -100
    return corrupted, recovery_labels, int(selected.sum().item())


def inverse_q_td_loss(
    policy_logits: torch.Tensor,
    next_policy_logits: torch.Tensor,
    target: torch.Tensor,
    done: torch.Tensor,
    *,
    gamma: float,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """论文 Eq.4：专家 transition 上的 inverse soft-Q TD 正则。"""
    if policy_logits.shape != next_policy_logits.shape:
        raise ValueError("policy_logits 与 next_policy_logits shape 必须一致")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma 必须在 [0, 1] 内，当前为 {gamma}")

    q_values = policy_logits.float()
    next_q_values = next_policy_logits.float()
    value = torch.logsumexp(q_values, dim=-1)
    log_policy = F.log_softmax(q_values, dim=-1)
    expert_log_policy = log_policy.gather(1, target[:, None]).squeeze(1)
    next_value = torch.logsumexp(next_q_values, dim=-1)
    bootstrap_value = torch.where(done.bool(), torch.zeros_like(next_value), next_value)
    residual = value + expert_log_policy - gamma * bootstrap_value

    valid_mask = (
        torch.ones_like(residual, dtype=torch.bool)
        if valid is None
        else valid.bool()
    )
    if not bool(valid_mask.any()):
        return (q_values.sum() + next_q_values.sum()) * 0.0
    return residual[valid_mask].square().mean()


def combined_loss(
    lm_logits: torch.Tensor,
    policy_logits: torch.Tensor,
    labels: torch.Tensor,
    target: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    tokenizer,
    config: StageConfig,
    next_policy_logits: torch.Tensor | None = None,
    done: torch.Tensor | None = None,
    td_valid: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    lm_loss = sft_loss(
        lm_logits,
        labels,
        input_ids,
        tokenizer=tokenizer,
        action_weight=config.action_token_loss_weight,
        structure_weight=config.structure_token_loss_weight,
        rationale_end_weight=config.rationale_end_token_loss_weight,
        action_boundary_weight=config.action_boundary_token_loss_weight,
    )
    policy_loss = F.cross_entropy(policy_logits.float(), target)
    lm_action_logits = lm_action_class_logits_from_lm_head(
        lm_logits,
        input_ids,
        labels,
        action_start_id=tokenizer.convert_tokens_to_ids(ACTION_START),
        action_end_id=tokenizer.convert_tokens_to_ids(ACTION_END),
        tokenizer=tokenizer,
    )
    target_template_scores = lm_action_logits.gather(1, target[:, None]).squeeze(1)
    if not bool((target_template_scores > -1e3).all()):
        raise RuntimeError(
            "LM action 合法模板与监督 span 无法对齐；请检查 tokenizer、Action 标签和特殊 token。"
        )
    lm_action_class_loss = F.cross_entropy(lm_action_logits.float(), target)
    consistency, lm_decode_indices, valid = action_consistency_loss(
        lm_logits,
        policy_logits,
        input_ids,
        labels,
        tokenizer=tokenizer,
        lm_class_logits=lm_action_logits,
    )
    if config.td_loss_weight > 0:
        if next_policy_logits is None or done is None:
            raise ValueError("启用 TD loss 时必须提供 next_policy_logits 与 done")
        td_loss = inverse_q_td_loss(
            policy_logits,
            next_policy_logits,
            target,
            done,
            gamma=config.td_gamma,
            valid=td_valid,
        )
    else:
        td_loss = policy_logits.float().sum() * 0.0
    total = (
        lm_loss
        + config.policy_loss_weight * policy_loss
        + config.consistency_loss_weight * consistency
        + config.lm_action_class_loss_weight * lm_action_class_loss
        + config.td_loss_weight * td_loss
    )
    return (
        total,
        lm_loss,
        policy_loss,
        lm_action_class_loss,
        consistency,
        td_loss,
        lm_decode_indices,
        valid,
    )


@torch.no_grad()
def generate_rationale_batch(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    start_id: int,
    end_id: int,
    max_new_tokens: int,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从 prompt 末尾自回归生成 <Rationale>...</Rationale>，供 policy 决策。"""
    gen_input_ids = prompt_ids
    gen_attention_mask = prompt_mask
    prompt_len = prompt_ids.size(1)

    eos_ids = [end_id]
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id != end_id:
        eos_ids.append(tokenizer.eos_token_id)

    was_training = model.causal_lm.training
    model.causal_lm.eval()
    gen_kwargs: dict = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_ids,
    )
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    else:
        gen_kwargs.update(do_sample=False)

    generated = model.causal_lm.generate(
        input_ids=gen_input_ids,
        attention_mask=gen_attention_mask,
        **gen_kwargs,
    )
    if was_training:
        model.causal_lm.train()

    # generate() 对提前停止的样本会用 pad_token_id 补齐；重建"因果发生过"的 attention_mask，
    # 只把停止符（含）之前的新增 token 标记为有效
    stop_ids = set(eos_ids)
    total_len = generated.size(1)
    attention_mask = torch.zeros_like(generated)
    attention_mask[:, :prompt_len] = gen_attention_mask
    for i in range(prompt_ids.size(0)):
        for j in range(prompt_len, total_len):
            attention_mask[i, j] = 1
            if int(generated[i, j].item()) in stop_ids:
                break

    return generated, attention_mask


def build_rationale_mask_batch(
    input_ids: torch.Tensor,
    *,
    rationale_start_id: int,
    rationale_end_id: int,
) -> torch.Tensor:
    masks = [
        build_rationale_mask(
            input_ids[i],
            rationale_start_id=rationale_start_id,
            rationale_end_id=rationale_end_id,
        )
        for i in range(input_ids.size(0))
    ]
    return torch.tensor(masks, dtype=torch.bool, device=input_ids.device)


def self_generated_policy_logits(
    model,
    tokenizer,
    batch: dict[str, torch.Tensor],
    *,
    start_id: int,
    end_id: int,
    max_new_tokens: int,
    temperature: float,
    detach_backbone: bool,
    teacher_policy_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """从自回归生成的完整 completion 中，仅 <Rationale> 区域池化后计算 policy_logits。"""
    prompt_ids, prompt_mask = extract_prompt_batch(
        batch["input_ids"],
        batch["attention_mask"],
        batch["labels"],
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_ids, gen_mask = generate_rationale_batch(
        model,
        tokenizer,
        prompt_ids,
        prompt_mask,
        start_id=start_id,
        end_id=end_id,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    rationale_mask = build_rationale_mask_batch(
        gen_ids, rationale_start_id=start_id, rationale_end_id=end_id
    )

    if detach_backbone:
        with torch.no_grad():
            enc_out = model.encoder(
                input_ids=gen_ids,
                attention_mask=gen_mask,
                output_hidden_states=True,
            )
            penultimate_hidden = get_penultimate_hidden(enc_out).detach()
        pooled = model.rationale_pooler(
            penultimate_hidden,
            rationale_mask=rationale_mask,
            attention_mask=gen_mask,
        )
        policy_logits = model.policy_head(pooled.to(dtype=model.policy_head.weight.dtype))
    else:
        outputs = model(
            input_ids=gen_ids,
            attention_mask=gen_mask,
            rationale_mask=rationale_mask,
        )
        policy_logits = outputs.policy_logits

    # 生成结果无 Rationale 区域时，不用其他 token 凑 policy，回退到标注 rationale
    if teacher_policy_logits is not None:
        missing_rationale = ~rationale_mask.any(dim=1)
        if missing_rationale.any():
            policy_logits = policy_logits.clone()
            policy_logits[missing_rationale] = teacher_policy_logits[missing_rationale]

    return policy_logits


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    device: torch.device,
    *,
    tokenizer,
    start_id: int,
    end_id: int,
    epoch: int,
    total_epochs: int,
    config: StageConfig,
    logger: TrainLogger | None = None,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_policy_acc = 0.0
    total_consist_acc = 0.0
    total_td_loss = 0.0
    total_batches = 0
    self_gen_batches = 0
    total_samples = len(dataloader.dataset)

    pbar = tqdm(
        dataloader,
        desc=f"Val   E{epoch}/{total_epochs}",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}",
    )
    total_steps = len(dataloader)
    for step, batch in enumerate(pbar, start=1):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            rationale_mask=batch["rationale_mask"],
        )

        # 验证总 loss 固定使用 teacher rationale，避免每个 epoch 因随机抽到不同数量的
        # 高损失 self-gen batch 而不可比较；自由生成能力由独立 generation validity 衡量。
        use_self_generated = False
        if use_self_generated:
            policy_logits = self_generated_policy_logits(
                model,
                tokenizer,
                batch,
                start_id=start_id,
                end_id=end_id,
                max_new_tokens=config.policy_gen_max_new_tokens,
                temperature=config.policy_gen_temperature,
                detach_backbone=config.policy_gen_detach_backbone,
                teacher_policy_logits=outputs.policy_logits,
            )
            self_gen_batches += 1
        else:
            policy_logits = outputs.policy_logits

        next_outputs = None
        next_policy_logits = None
        if config.td_loss_weight > 0:
            # Keep the TD transition in the same rationale condition as the
            # current state.  Previously a self-generated current rationale
            # was paired with the dataset rationale of the next state, which
            # silently changed x_{t+1} between teacher and self-generated
            # batches.
            next_policy_batch = {
                "input_ids": batch["next_input_ids"],
                "attention_mask": batch["next_attention_mask"],
                "labels": batch.get("next_labels", batch["labels"]),
                "rationale_mask": batch["next_rationale_mask"],
            }
            next_outputs = model(
                input_ids=batch["next_input_ids"],
                attention_mask=batch["next_attention_mask"],
                rationale_mask=batch["next_rationale_mask"],
                compute_lm_logits=False,
            )
            next_policy_logits = next_outputs.policy_logits
        (
            loss,
            lm_loss,
            policy_loss,
            lm_action_loss,
            consistency,
            td_loss,
            lm_decode_indices,
            valid,
        ) = combined_loss(
            outputs.logits,
            policy_logits,
            batch["labels"],
            batch["target"],
            batch["input_ids"],
            tokenizer=tokenizer,
            config=config,
            next_policy_logits=next_policy_logits,
            done=batch.get("done"),
            td_valid=batch.get("td_valid"),
        )
        acc = token_accuracy(outputs.logits, batch["labels"])
        policy_acc = policy_accuracy(policy_logits, batch["target"])
        consist_acc = consistency_accuracy(policy_logits, lm_decode_indices, valid)

        total_loss += loss.item()
        total_acc += acc
        total_policy_acc += policy_acc
        total_consist_acc += consist_acc
        total_td_loss += td_loss.item()
        total_batches += 1

        avg_loss = total_loss / total_batches
        avg_acc = total_acc / total_batches
        avg_policy_acc = total_policy_acc / total_batches
        avg_consist_acc = total_consist_acc / total_batches
        avg_td_loss = total_td_loss / total_batches
        gen_ratio = self_gen_batches / total_batches
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            lm=f"{lm_loss.item():.4f}",
            policy=f"{policy_loss.item():.4f}",
            lm_action=f"{lm_action_loss.item():.4f}",
            consist=f"{consistency.item():.4f}",
            td=f"{td_loss.item():.4f}",
            avg_loss=f"{avg_loss:.4f}",
            acc=f"{avg_acc:.2%}",
            policy_acc=f"{avg_policy_acc:.2%}",
            consist_acc=f"{avg_consist_acc:.2%}",
            gen_ratio=f"{gen_ratio:.2%}",
            samples=f"{step * dataloader.batch_size}/{total_samples}",
        )
        if logger is not None:
            logger.log_step(
                phase="val",
                epoch=epoch,
                step=step,
                total_steps=total_steps,
                loss=avg_loss,
                acc=avg_acc,
                extra=(
                    f"policy_acc={avg_policy_acc:.4%} consist_acc={avg_consist_acc:.4%} "
                    f"self_gen_ratio={gen_ratio:.4%} td_loss={avg_td_loss:.6f}"
                ),
            )
        del (
            outputs,
            policy_logits,
            loss,
            lm_loss,
            policy_loss,
            lm_action_loss,
            consistency,
            td_loss,
            lm_decode_indices,
            valid,
            next_outputs,
            next_policy_logits,
        )

    n = max(total_batches, 1)
    return total_loss / n, total_acc / n, total_policy_acc / n


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device: torch.device,
    *,
    tokenizer,
    start_id: int,
    end_id: int,
    epoch: int,
    total_epochs: int,
    lr: float,
    config: StageConfig,
    logger: TrainLogger | None = None,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total_policy_acc = 0.0
    total_consist_acc = 0.0
    total_td_loss = 0.0
    total_recovery_loss = 0.0
    total_recovery_batches = 0
    total_corrupted_tokens = 0
    total_batches = 0
    self_gen_batches = 0
    total_samples = len(dataloader.dataset)

    pbar = tqdm(
        dataloader,
        desc=f"Train E{epoch}/{total_epochs}",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}",
    )
    total_steps = len(dataloader)
    optimizer.zero_grad()
    for step, batch in enumerate(pbar, start=1):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            rationale_mask=batch["rationale_mask"],
        )

        use_self_generated = should_use_self_generated_policy(
            config.policy_teacher_ratio, config.policy_self_gen_ratio
        )
        if use_self_generated:
            policy_logits = self_generated_policy_logits(
                model,
                tokenizer,
                batch,
                start_id=start_id,
                end_id=end_id,
                max_new_tokens=config.policy_gen_max_new_tokens,
                temperature=config.policy_gen_temperature,
                detach_backbone=config.policy_gen_detach_backbone,
                teacher_policy_logits=outputs.policy_logits,
            )
            self_gen_batches += 1
        else:
            policy_logits = outputs.policy_logits

        next_outputs = None
        next_policy_logits = None
        if config.td_loss_weight > 0:
            next_policy_batch = {
                "input_ids": batch["next_input_ids"],
                "attention_mask": batch["next_attention_mask"],
                "labels": batch.get("next_labels", batch["labels"]),
                "rationale_mask": batch["next_rationale_mask"],
            }
            next_outputs = model(
                input_ids=batch["next_input_ids"],
                attention_mask=batch["next_attention_mask"],
                rationale_mask=batch["next_rationale_mask"],
                compute_lm_logits=False,
            )
            next_policy_logits = next_outputs.policy_logits
            if use_self_generated:
                next_policy_logits = self_generated_policy_logits(
                    model,
                    tokenizer,
                    next_policy_batch,
                    start_id=start_id,
                    end_id=end_id,
                    max_new_tokens=config.policy_gen_max_new_tokens,
                    temperature=config.policy_gen_temperature,
                    detach_backbone=config.policy_gen_detach_backbone,
                    teacher_policy_logits=next_outputs.policy_logits,
                )

        (
            loss,
            lm_loss,
            policy_loss,
            lm_action_loss,
            consistency,
            td_loss,
            lm_decode_indices,
            valid,
        ) = combined_loss(
            outputs.logits,
            policy_logits,
            batch["labels"],
            batch["target"],
            batch["input_ids"],
            tokenizer=tokenizer,
            config=config,
            next_policy_logits=next_policy_logits,
            done=batch.get("done"),
            td_valid=batch.get("td_valid"),
        )
        acc = token_accuracy(outputs.logits, batch["labels"])
        policy_acc = policy_accuracy(policy_logits, batch["target"])
        consist_acc = consistency_accuracy(policy_logits, lm_decode_indices, valid)
        lm_loss_value = lm_loss.item()
        policy_loss_value = policy_loss.item()
        lm_action_loss_value = lm_action_loss.item()
        consistency_value = consistency.item()
        td_loss_value = td_loss.item()

        recovery_loss_value = 0.0
        corrupted_tokens = 0
        recovery_input_ids: torch.Tensor | None = None
        recovery_labels: torch.Tensor | None = None
        if (
            config.recovery_loss_weight > 0
            and torch.rand(()).item() < config.recovery_step_ratio
        ):
            recovery_input_ids, recovery_labels, corrupted_tokens = build_self_error_recovery_inputs(
                outputs.logits.detach(),
                batch["input_ids"],
                batch["labels"],
                batch["rationale_mask"],
                tokenizer=tokenizer,
                error_token_ratio=config.recovery_error_token_ratio,
            )

        accumulation_steps = config.gradient_accumulation_steps
        group_start = ((step - 1) // accumulation_steps) * accumulation_steps
        group_size = min(accumulation_steps, len(dataloader) - group_start)
        base_loss_value = loss.detach()
        (loss / group_size).backward()
        del (
            outputs,
            policy_logits,
            loss,
            lm_loss,
            policy_loss,
            lm_action_loss,
            consistency,
            td_loss,
            lm_decode_indices,
            valid,
            next_outputs,
            next_policy_logits,
        )
        # 先释放正常 teacher/self-gen 前向图，再构建 recovery 图，避免两个 0.8B
        # 模型 activation graph 同时驻留导致显存峰值翻倍。
        if (
            corrupted_tokens
            and recovery_input_ids is not None
            and recovery_labels is not None
        ):
            recovery_outputs = model(
                input_ids=recovery_input_ids,
                attention_mask=batch["attention_mask"],
                rationale_mask=batch["rationale_mask"],
            )
            recovery_loss = sft_loss(
                recovery_outputs.logits,
                recovery_labels,
                batch["input_ids"],
                tokenizer=tokenizer,
                action_weight=config.action_token_loss_weight,
                structure_weight=config.structure_token_loss_weight,
                rationale_end_weight=config.rationale_end_token_loss_weight,
                action_boundary_weight=config.action_boundary_token_loss_weight,
            )
            (config.recovery_loss_weight * recovery_loss / group_size).backward()
            recovery_loss_value = recovery_loss.item()
            del recovery_outputs, recovery_loss
        reported_loss = base_loss_value + config.recovery_loss_weight * recovery_loss_value
        should_step = step % accumulation_steps == 0 or step == len(dataloader)
        if should_step:
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    config.grad_clip,
                )
            optimizer.step()
            optimizer.zero_grad()

        total_loss += reported_loss.item()
        total_acc += acc
        total_policy_acc += policy_acc
        total_consist_acc += consist_acc
        total_td_loss += td_loss_value
        if corrupted_tokens:
            total_recovery_loss += recovery_loss_value
            total_recovery_batches += 1
            total_corrupted_tokens += corrupted_tokens
        total_batches += 1

        avg_loss = total_loss / total_batches
        avg_acc = total_acc / total_batches
        avg_policy_acc = total_policy_acc / total_batches
        avg_consist_acc = total_consist_acc / total_batches
        avg_td_loss = total_td_loss / total_batches
        gen_ratio = self_gen_batches / total_batches
        avg_recovery_loss = total_recovery_loss / max(total_recovery_batches, 1)
        pbar.set_postfix(
            loss=f"{reported_loss.item():.4f}",
            lm=f"{lm_loss_value:.4f}",
            policy=f"{policy_loss_value:.4f}",
            lm_action=f"{lm_action_loss_value:.4f}",
            recovery=f"{avg_recovery_loss:.4f}",
            corrupt=total_corrupted_tokens,
            consist=f"{consistency_value:.4f}",
            td=f"{td_loss_value:.4f}",
            avg_loss=f"{avg_loss:.4f}",
            acc=f"{avg_acc:.2%}",
            policy_acc=f"{avg_policy_acc:.2%}",
            consist_acc=f"{avg_consist_acc:.2%}",
            gen_ratio=f"{gen_ratio:.2%}",
            lr=f"{lr:.2e}",
            samples=f"{step * dataloader.batch_size}/{total_samples}",
        )
        if logger is not None:
            logger.log_step(
                phase="train",
                epoch=epoch,
                step=step,
                total_steps=total_steps,
                loss=avg_loss,
                acc=avg_acc,
                extra=(
                    f"policy_acc={avg_policy_acc:.4%} consist_acc={avg_consist_acc:.4%} "
                    f"self_gen_ratio={gen_ratio:.4%} recovery_loss={avg_recovery_loss:.6f} "
                    f"td_loss={avg_td_loss:.6f} "
                    f"recovery_batches={total_recovery_batches} "
                    f"corrupted_tokens={total_corrupted_tokens}"
                ),
            )

    n = max(total_batches, 1)
    return total_loss / n, total_acc / n, total_policy_acc / n


def load_model_and_tokenizer(
    device: torch.device,
    config: StageConfig,
):
    load_kwargs: dict = {"trust_remote_code": True}
    if config.local_only:
        load_kwargs["local_files_only"] = True

    if config.init_checkpoint is not None and (config.init_checkpoint / "meta.json").is_file():
        # 从已保存的 RationaleDualHeadLLM 检查点恢复（保留 policy head 权重）
        model, tokenizer = load_rationale_checkpoint(
            config.init_checkpoint,
            device=device,
            **load_kwargs,
        )
        model.train()
    else:
        model_path = str(config.init_checkpoint) if config.init_checkpoint is not None else config.model
        model, tokenizer = load_rationale_dual_head(
            model_path,
            special_tokens=SFT_SPECIAL_TOKENS,
            device=device,
            **load_kwargs,
        )

    added_tokens = tokenizer.add_special_tokens(
        {"additional_special_tokens": SFT_SPECIAL_TOKENS}
    )
    if added_tokens:
        model.causal_lm.resize_token_embeddings(len(tokenizer))

    token_ids: list[int] = []
    for token in SFT_SPECIAL_TOKENS:
        encoded = tokenizer(token, add_special_tokens=False)["input_ids"]
        if len(encoded) != 1:
            raise RuntimeError(
                f"结构 token {token!r} 必须编码为单个 token，实际为 {encoded}"
            )
        token_ids.append(encoded[0])
    if len(set(token_ids)) != len(SFT_SPECIAL_TOKENS):
        raise RuntimeError(
            f"结构 token ID 必须互不相同，实际为 {dict(zip(SFT_SPECIAL_TOKENS, token_ids))}"
        )

    if config.train_backbone == "frozen":
        freeze_rationale_backbone(model)
    elif config.train_backbone == "lora":
        apply_lora_to_backbone(model, special_token_ids=token_ids)
    else:
        raise ValueError(f"未知 train_backbone={config.train_backbone!r}")

    return model, tokenizer


def _module_name(model, target_module) -> str:
    for name, module in model.named_modules():
        if module is target_module:
            return name
    raise RuntimeError(f"无法在 {type(model).__name__} 中定位模块 {target_module!r}")


def apply_lora_to_backbone(model, *, special_token_ids: list[int]) -> None:
    """给 backbone 挂 LoRA，并仅开放四个新增 token 的输入/输出词表行。"""
    input_embedding_name = _module_name(
        model.causal_lm, model.causal_lm.get_input_embeddings()
    )
    output_embedding_name = _module_name(
        model.causal_lm, model.causal_lm.get_output_embeddings()
    )
    trainable_token_indices = {
        input_embedding_name: special_token_ids,
        output_embedding_name: special_token_ids,
    }
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        modules_to_save=LORA_MODULES_TO_SAVE or None,
        trainable_token_indices=trainable_token_indices,
        task_type="CAUSAL_LM",
    )
    model.causal_lm = get_peft_model(model.causal_lm, lora_config)
    model._backbone_frozen = False
    model.causal_lm.print_trainable_parameters()


def run_training(config: StageConfig, *, training_stage: int) -> Path:
    """Train one explicit profile and return its dense final checkpoint.

    Keeping the profile injectable lets matched baselines reuse the exact
    model, loss, checkpoint, and generation-gate implementation without
    mutating ``STAGE_CONFIGS`` or copying the training loop.
    """

    validate_stage_config(config)
    torch.manual_seed(config.seed)
    data_provenance = build_training_data_provenance(
        config, training_stage=training_stage
    )

    if config.init_checkpoint is not None and not (config.init_checkpoint / "meta.json").is_file():
        raise FileNotFoundError(
            f"training_stage={training_stage} 需要先完成前一阶段并生成 "
            f"{config.init_checkpoint}。阶段路径由 STAGE_CONFIGS 自动决定。"
        )
    if config.init_checkpoint is not None:
        validate_checkpoint_data_provenance(config.init_checkpoint, data_provenance)
        validation_path = config.init_checkpoint / "generation_validation.json"
        if not validation_path.is_file():
            raise FileNotFoundError(
                f"前序 checkpoint 缺少自由生成验收报告 {validation_path}。"
                "旧版 checkpoint 未经过无强制补标签验证，必须从新版 stage1 重新训练。"
            )
        previous_validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if not previous_validation.get("passed", False):
            raise RuntimeError(
                f"前序 checkpoint 自由生成合法率仅为 "
                f"{previous_validation.get('valid_rate', 0.0):.2%}，未通过验收；"
                "禁止进入下一 stage。"
            )

    device = torch.device(
        config.device if config.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, tokenizer = load_model_and_tokenizer(device, config)
    start_id = tokenizer.convert_tokens_to_ids(RATIONALE_START)
    end_id = tokenizer.convert_tokens_to_ids(RATIONALE_END)

    train_samples = load_sft_samples(config.data_dir)
    if not train_samples:
        raise RuntimeError(
            f"在 {config.data_dir} 中未找到含 explanation、state 与 action 的训练样本。"
        )

    dataset = SFTDataset(
        train_samples,
        tokenizer,
        max_length=config.max_length,
        include_td=config.td_loss_weight > 0,
    )

    if config.validation_data_dir is not None:
        validation_samples = load_sft_samples(config.validation_data_dir)
        if not validation_samples:
            raise RuntimeError(
                f"在 {config.validation_data_dir} 中未找到含 explanation、state 与 action 的验证样本。"
            )
        train_lessons = {str(sample.get("lesson_id")) for sample in train_samples}
        validation_lessons = {
            str(sample.get("lesson_id")) for sample in validation_samples
        }
        overlap = sorted(train_lessons & validation_lessons)
        if overlap:
            raise RuntimeError(f"train/validation lesson 泄漏: {overlap}")
        train_dataset = dataset
        val_dataset = SFTDataset(
            validation_samples,
            tokenizer,
            max_length=config.max_length,
            include_td=config.td_loss_weight > 0,
        )
    elif config.val_ratio > 0:
        val_size = max(1, int(len(dataset) * config.val_ratio))
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(config.seed),
        )
    else:
        train_dataset = dataset
        val_dataset = None

    collate_fn = partial(collate_sft_batch, pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=config.batch_size, collate_fn=collate_fn)
        if val_dataset is not None
        else None
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.lr,
    )

    logger = TrainLogger("SFT")
    logger.info(f"device={device}")
    logger.info(
        f"samples={len(dataset)} train={len(train_dataset)} "
        f"val={len(val_dataset) if val_dataset else 0}"
    )
    logger.info(
        f"batch_size={config.batch_size} train_batches={len(train_loader)} "
        f"val_batches={len(val_loader) if val_loader else 0} "
        f"gradient_accumulation_steps={config.gradient_accumulation_steps} "
        f"effective_batch_size={config.batch_size * config.gradient_accumulation_steps}"
    )
    logger.info(f"epochs={config.epochs} lr={config.lr} model={config.model}")
    logger.info(
        f"training_stage={training_stage} stage_name={config.name} "
        f"init_checkpoint={config.init_checkpoint} output_dir={config.output_dir} "
        f"train_backbone={config.train_backbone} grad_clip={config.grad_clip}"
    )
    if config.train_backbone == "lora":
        logger.info(
            f"lora_r={LORA_R} lora_alpha={LORA_ALPHA} lora_dropout={LORA_DROPOUT} "
            f"lora_target_modules={LORA_TARGET_MODULES} "
            f"selective_trainable_tokens={SFT_SPECIAL_TOKENS}"
        )
    logger.info(f"special_tokens={SFT_SPECIAL_TOKENS}")
    logger.info(
        f"policy_loss_weight={config.policy_loss_weight} "
        f"consistency_loss_weight={config.consistency_loss_weight} "
        f"lm_action_class_loss_weight={config.lm_action_class_loss_weight} "
        f"td_loss_weight={config.td_loss_weight} td_gamma={config.td_gamma} "
        f"action_token_loss_weight={config.action_token_loss_weight} "
        f"structure_token_loss_weight={config.structure_token_loss_weight} "
        f"rationale_end_token_loss_weight={config.rationale_end_token_loss_weight} "
        f"action_boundary_token_loss_weight={config.action_boundary_token_loss_weight}"
    )
    logger.info(
        f"policy_teacher_ratio={config.policy_teacher_ratio} "
        f"policy_self_gen_ratio={config.policy_self_gen_ratio} "
        f"policy_gen_max_new_tokens={config.policy_gen_max_new_tokens} "
        f"policy_gen_temperature={config.policy_gen_temperature} "
        f"policy_gen_detach_backbone={config.policy_gen_detach_backbone}"
    )
    logger.info(
        f"recovery_loss_weight={config.recovery_loss_weight} "
        f"recovery_error_token_ratio={config.recovery_error_token_ratio} "
        f"recovery_step_ratio={config.recovery_step_ratio} "
        f"generation_eval_samples={config.generation_eval_samples} "
        f"generation_eval_max_new_tokens={config.generation_eval_max_new_tokens} "
        f"generation_valid_rate_threshold={config.generation_valid_rate_threshold}"
    )

    print(f"设备: {device}")
    print(f"训练阶段: {training_stage} | {config.name}")
    print(f"样本数: {len(dataset)} (训练 {len(train_dataset)}, 验证 {len(val_dataset) if val_dataset else 0})")
    print(
        f"物理批大小: {config.batch_size} | "
        f"梯度累积: {config.gradient_accumulation_steps} | "
        f"有效批大小: {config.batch_size * config.gradient_accumulation_steps} | "
        f"训练批数: {len(train_loader)} | 验证批数: {len(val_loader) if val_loader else 0}"
    )
    print(f"特殊 token: {SFT_SPECIAL_TOKENS}")
    print(f"日志文件: {logger.path}")

    final_train_loss = 0.0
    final_train_acc = 0.0
    final_train_policy_acc = 0.0
    final_val_loss: float | None = None
    final_val_acc: float | None = None
    final_val_policy_acc: float | None = None
    final_generation_metrics: GenerationValidityMetrics | None = None

    epoch_pbar = tqdm(
        range(1, config.epochs + 1),
        desc="Epoch",
        unit="epoch",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}",
    )
    for epoch in epoch_pbar:
        train_loss, train_acc, train_policy_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            tokenizer=tokenizer,
            start_id=start_id,
            end_id=end_id,
            epoch=epoch,
            total_epochs=config.epochs,
            lr=config.lr,
            config=config,
            logger=logger,
        )
        final_train_loss = train_loss
        final_train_acc = train_acc
        final_train_policy_acc = train_policy_acc

        if val_loader is not None:
            val_loss, val_acc, val_policy_acc = evaluate(
                model,
                val_loader,
                device,
                tokenizer=tokenizer,
                start_id=start_id,
                end_id=end_id,
                epoch=epoch,
                total_epochs=config.epochs,
                config=config,
                logger=logger,
            )
            generation_metrics = evaluate_generation_validity(
                model,
                tokenizer,
                val_loader,
                device,
                sample_limit=config.generation_eval_samples,
                max_new_tokens=config.generation_eval_max_new_tokens,
            )
            final_generation_metrics = generation_metrics
            final_val_loss = val_loss
            final_val_acc = val_acc
            final_val_policy_acc = val_policy_acc
            epoch_pbar.set_postfix(
                train_loss=f"{train_loss:.4f}",
                train_acc=f"{train_acc:.2%}",
                train_policy_acc=f"{train_policy_acc:.2%}",
                val_loss=f"{val_loss:.4f}",
                val_acc=f"{val_acc:.2%}",
                val_policy_acc=f"{val_policy_acc:.2%}",
                format_valid=f"{generation_metrics.valid_rate:.2%}",
            )
            logger.log_epoch(
                epoch=epoch,
                total_epochs=config.epochs,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
                extra=(
                    f"train_policy_acc={train_policy_acc:.4%} "
                    f"val_policy_acc={val_policy_acc:.4%} "
                    f"generation_valid_rate={generation_metrics.valid_rate:.4%} "
                    f"structure_valid_rate={generation_metrics.structure_valid_rate:.4%} "
                    f"degeneration_rate={generation_metrics.degeneration_rate:.4%} "
                    f"rationale_closed_rate={generation_metrics.rationale_closed_rate:.4%} "
                    f"action_closed_rate={generation_metrics.action_closed_rate:.4%} "
                    f"generation_hit_length_limit={generation_metrics.hit_length_limit}"
                ),
            )
            tqdm.write(
                f"Epoch {epoch}/{config.epochs} 完成 | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.2%} "
                f"train_policy_acc={train_policy_acc:.2%} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.2%} "
                f"val_policy_acc={val_policy_acc:.2%} | "
                f"format_valid={generation_metrics.valid_rate:.2%} "
                f"structure_valid={generation_metrics.structure_valid_rate:.2%} "
                f"degenerate={generation_metrics.degeneration_rate:.2%} "
                f"rationale_closed={generation_metrics.rationale_closed_rate:.2%} "
                f"action_closed={generation_metrics.action_closed_rate:.2%} "
                f"hit_limit={generation_metrics.hit_length_limit}/{generation_metrics.total}"
            )
            for invalid_example in generation_metrics.invalid_examples:
                logger.info(f"generation_invalid_example={invalid_example!r}")
        else:
            epoch_pbar.set_postfix(
                train_loss=f"{train_loss:.4f}",
                train_acc=f"{train_acc:.2%}",
                train_policy_acc=f"{train_policy_acc:.2%}",
            )
            logger.log_epoch(
                epoch=epoch,
                total_epochs=config.epochs,
                train_loss=train_loss,
                train_acc=train_acc,
                extra=f"train_policy_acc={train_policy_acc:.4%}",
            )
            tqdm.write(
                f"Epoch {epoch}/{config.epochs} 完成 | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.2%} "
                f"train_policy_acc={train_policy_acc:.2%}"
            )

        epoch_checkpoint = _save_epoch_checkpoint(
            model,
            tokenizer,
            config.output_dir,
            epoch=epoch,
            config=config,
            training_stage=training_stage,
        )
        logger.info(f"epoch_checkpoint={epoch_checkpoint}")
        tqdm.write(f"Epoch {epoch} checkpoint 已保存到 {epoch_checkpoint}")

    logger.log_final(
        train_loss=final_train_loss,
        train_acc=final_train_acc,
        val_loss=final_val_loss,
        val_acc=final_val_acc,
        extra=(
            f"train_policy_acc={final_train_policy_acc:.4%}"
            + (
                f" val_policy_acc={final_val_policy_acc:.4%}"
                if final_val_policy_acc is not None
                else ""
            )
            + (
                f" generation_valid_rate={final_generation_metrics.valid_rate:.4%}"
                f" structure_valid_rate={final_generation_metrics.structure_valid_rate:.4%}"
                f" degeneration_rate={final_generation_metrics.degeneration_rate:.4%}"
                f" rationale_closed_rate={final_generation_metrics.rationale_closed_rate:.4%}"
                f" action_closed_rate={final_generation_metrics.action_closed_rate:.4%}"
                if final_generation_metrics is not None
                else ""
            )
        ),
    )
    save_checkpoint(
        model,
        tokenizer,
        config.output_dir,
        "final",
        base_model=config.model,
    )
    final_checkpoint = config.output_dir / "final"
    (final_checkpoint / DATA_PROVENANCE_FILE).write_text(
        json.dumps(data_provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if final_generation_metrics is not None:
        generation_report = {
            "sample_count": final_generation_metrics.total,
            "valid_count": final_generation_metrics.valid,
            "valid_rate": final_generation_metrics.valid_rate,
            "structure_valid_count": final_generation_metrics.structure_valid,
            "structure_valid_rate": final_generation_metrics.structure_valid_rate,
            "degenerate_count": final_generation_metrics.degenerate,
            "degeneration_rate": final_generation_metrics.degeneration_rate,
            "rationale_closed_rate": final_generation_metrics.rationale_closed_rate,
            "action_closed_rate": final_generation_metrics.action_closed_rate,
            "hit_length_limit": final_generation_metrics.hit_length_limit,
            "threshold": config.generation_valid_rate_threshold,
            "passed": (
                final_generation_metrics.valid_rate
                >= config.generation_valid_rate_threshold
            ),
            "invalid_examples": list(final_generation_metrics.invalid_examples),
        }
        (final_checkpoint / "generation_validation.json").write_text(
            json.dumps(generation_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(f"模型已保存到 {config.output_dir / 'final'}")
    if (
        final_generation_metrics is not None
        and final_generation_metrics.valid_rate < config.generation_valid_rate_threshold
    ):
        raise RuntimeError(
            f"training_stage={training_stage} 自由生成合法率 "
            f"{final_generation_metrics.valid_rate:.2%} 未达到 "
            f"{config.generation_valid_rate_threshold:.2%}；不要进入下一 stage。"
        )
    return config.output_dir / "final"


def main() -> None:
    run_training(
        get_stage_config(TRAINING_STAGE),
        training_stage=TRAINING_STAGE,
    )


if __name__ == "__main__":
    main()
