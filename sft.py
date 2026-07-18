"""监督微调（SFT）：Rationale 切片双头 — LM 生成 + policy 分类。"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from iqlearning.data import (
    RATIONALE_END,
    RATIONALE_START,
    RATIONALE_TOKENS,
    SFTDataset,
    action_consistency_loss,
    build_rationale_mask,
    collate_sft_batch,
    load_sft_samples,
)
from iqlearning.model import (
    freeze_rationale_backbone,
    get_causal_lm_encoder,
    get_penultimate_hidden,
    load_rationale_checkpoint,
    load_rationale_dual_head,
    save_rationale_checkpoint,
)
from iqlearning.train_log import TrainLogger

DATA_DIR = Path("data")
MODEL = "Qwen/Qwen3.5-0.8B"
EPOCHS = 3
BATCH_SIZE = 4
MAX_LENGTH = 512
VAL_RATIO = 0.1
SEED = 42
DEVICE = None
LOCAL_ONLY = False
GRAD_CLIP = 1.0           # 梯度裁剪最大范数（0 表示不裁剪）
POLICY_LOSS_WEIGHT = 1.0  # L2：解释区域 pooled 特征上的 action 分类损失权重
CONSISTENCY_LOSS_WEIGHT = 1.0  # LM 动作前缀 31 维分布与 policy logits 的一致性 CE 权重

# ===== 两阶段训练 =====
# 阶段 1：冻结 CausalLM backbone，只训练 rationale_pooler + policy_head + lm_head。
# 阶段 2：从阶段 1 的 checkpoint 出发，解冻 backbone 但改用 LoRA 适配器微调
#         （基座权重仍冻结，只训练新增的 LoRA A/B 矩阵，可训练参数量远小于全量微调）。
#         训练结束保存前会自动把 LoRA 增量合并回稠密权重（merge_and_unload），
#         checkpoint 仍是普通 RationaleDualHeadLLM 格式，test_sft.py / inferenceRD.py 无需改动即可直接加载。
TRAINING_STAGE = 1  # 1 | 2

STAGE1_OUTPUT_DIR = Path("checkpoints/sft_stage1")
STAGE2_OUTPUT_DIR = Path("checkpoints/sft_stage2")
STAGE1_LR = 2e-5
STAGE2_LR = 1e-4  # LoRA 可训练参数少，通常用比全量微调更大的学习率

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
# 目标模块名以 Qwen 系列（Llama 风格）注意力/MLP 投影层命名为准，如换 backbone 需要相应调整
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_MODULES_TO_SAVE = ["lm_head"]  # 阶段二仍对这些模块做全量训练（不套 LoRA）；置空列表则 lm_head 也随 backbone 冻结

if TRAINING_STAGE == 1:
    OUTPUT_DIR = STAGE1_OUTPUT_DIR
    LR = STAGE1_LR
    INIT_CHECKPOINT: Path | None = None
elif TRAINING_STAGE == 2:
    OUTPUT_DIR = STAGE2_OUTPUT_DIR
    LR = STAGE2_LR
    INIT_CHECKPOINT = STAGE1_OUTPUT_DIR / "final"  # 阶段二默认从阶段一的最终 checkpoint 续训
else:
    raise ValueError(f"未知 TRAINING_STAGE={TRAINING_STAGE}，仅支持 1（冻结 backbone）或 2（LoRA 微调）")

# policy head 的输入来源：每个 step 以 POLICY_SELF_GEN_RATIO 的概率，
# 用当前模型从 prompt 末尾自回归生成的完整 completion 中，仅 <Rationale> 区域
# 池化后算 policy_logits（动作前缀不参与 policy）；生成无 tag 时回退到标注 rationale。
# 否则沿用标注 explanation 的隐藏态（teacher forcing）。
# 0.0 = 全部走标注文本；1.0 = 全部自回归生成；中间值按概率随机混合（scheduled sampling）。
POLICY_SELF_GEN_RATIO = 1.0
POLICY_GEN_MAX_NEW_TOKENS = 128   # 自生成 completion 的最大新 token 数
POLICY_GEN_TEMPERATURE = 0.8      # 采样温度（>0 为采样；<=0 退化为贪心解码）
POLICY_GEN_DETACH_BACKBONE = True  # True: policy loss 只更新 pooler+policy_head；False: 梯度也回传 backbone/lm_head


def should_use_self_generated_policy(ratio: float = POLICY_SELF_GEN_RATIO) -> bool:
    """按 POLICY_SELF_GEN_RATIO 概率决定当前 step 是否用自回归生成的 rationale 算 policy_logits。"""
    if ratio <= 0:
        return False
    if ratio >= 1:
        return True
    return torch.rand(()).item() < ratio


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = labels[..., 1:].contiguous()
    flat_labels = shift_labels.reshape(-1)
    valid = flat_labels != -100
    if valid.sum() == 0:
        return shift_logits.sum() * 0.0
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1))[valid],
        flat_labels[valid],
    )


@torch.no_grad()
def token_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    mask = shift_labels != -100
    if mask.sum().item() == 0:
        return 0.0
    pred = shift_logits.argmax(dim=-1)
    correct = (pred == shift_labels) & mask
    return correct.sum().item() / mask.sum().item()


@torch.no_grad()
def policy_accuracy(policy_logits: torch.Tensor, target: torch.Tensor) -> float:
    if policy_logits.size(0) == 0:
        return 0.0
    pred = policy_logits.argmax(dim=-1)
    return (pred == target).float().mean().item()


@torch.no_grad()
def consistency_accuracy(
    policy_logits: torch.Tensor,
    lm_decode_indices: torch.Tensor,
    valid: torch.Tensor,
) -> float:
    if valid.sum().item() == 0:
        return 0.0
    pred = policy_logits.argmax(dim=-1)
    match = (pred == lm_decode_indices) & valid
    return match.sum().item() / valid.sum().item()


def combined_loss(
    lm_logits: torch.Tensor,
    policy_logits: torch.Tensor,
    labels: torch.Tensor,
    target: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    rationale_start_id: int,
    tokenizer,
    policy_weight: float,
    consistency_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lm_loss = sft_loss(lm_logits, labels)
    policy_loss = F.cross_entropy(policy_logits.float(), target)
    consistency, lm_decode_indices, valid = action_consistency_loss(
        lm_logits,
        policy_logits,
        input_ids,
        labels,
        rationale_start_id=rationale_start_id,
        tokenizer=tokenizer,
    )
    total = (
        lm_loss
        + policy_weight * policy_loss
        + consistency_weight * consistency
    )
    return total, lm_loss, policy_loss, consistency, lm_decode_indices, valid


def extract_prompt_batch(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    从右侧 pad 的 (prompt+completion) batch 中还原每条样本的 prompt 部分
    （labels 中第一个非 -100 位置之前即为 prompt），重新做左侧 pad 以便批量生成。
    """
    batch_size, seq_len = input_ids.shape
    prompt_lens = []
    for i in range(batch_size):
        nz = (labels[i] != -100).nonzero(as_tuple=True)[0]
        prompt_len = int(nz[0].item()) if nz.numel() > 0 else seq_len
        prompt_lens.append(max(prompt_len, 1))

    max_prompt_len = max(prompt_lens)
    device = input_ids.device
    left_ids = torch.full(
        (batch_size, max_prompt_len), pad_token_id, dtype=input_ids.dtype, device=device
    )
    left_mask = torch.zeros((batch_size, max_prompt_len), dtype=attention_mask.dtype, device=device)
    for i, plen in enumerate(prompt_lens):
        left_ids[i, max_prompt_len - plen:] = input_ids[i, :plen]
        left_mask[i, max_prompt_len - plen:] = attention_mask[i, :plen]
    return left_ids, left_mask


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
    """从 prompt 末尾自回归生成完整 completion（动作前缀 + <Rationale>...</Rationale>）。"""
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

    # 生成结果无 Rationale 区域时，不用动作前缀/末 token 凑 policy，回退到标注 rationale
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
    logger: TrainLogger | None = None,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_policy_acc = 0.0
    total_consist_acc = 0.0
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

        use_self_generated = should_use_self_generated_policy()
        if use_self_generated:
            policy_logits = self_generated_policy_logits(
                model,
                tokenizer,
                batch,
                start_id=start_id,
                end_id=end_id,
                max_new_tokens=POLICY_GEN_MAX_NEW_TOKENS,
                temperature=POLICY_GEN_TEMPERATURE,
                detach_backbone=POLICY_GEN_DETACH_BACKBONE,
                teacher_policy_logits=outputs.policy_logits,
            )
            self_gen_batches += 1
        else:
            policy_logits = outputs.policy_logits

        loss, lm_loss, policy_loss, consistency, lm_decode_indices, valid = combined_loss(
            outputs.logits,
            policy_logits,
            batch["labels"],
            batch["target"],
            batch["input_ids"],
            rationale_start_id=start_id,
            tokenizer=tokenizer,
            policy_weight=POLICY_LOSS_WEIGHT,
            consistency_weight=CONSISTENCY_LOSS_WEIGHT,
        )
        acc = token_accuracy(outputs.logits, batch["labels"])
        policy_acc = policy_accuracy(policy_logits, batch["target"])
        consist_acc = consistency_accuracy(policy_logits, lm_decode_indices, valid)

        total_loss += loss.item()
        total_acc += acc
        total_policy_acc += policy_acc
        total_consist_acc += consist_acc
        total_batches += 1

        avg_loss = total_loss / total_batches
        avg_acc = total_acc / total_batches
        avg_policy_acc = total_policy_acc / total_batches
        avg_consist_acc = total_consist_acc / total_batches
        gen_ratio = self_gen_batches / total_batches
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            lm=f"{lm_loss.item():.4f}",
            policy=f"{policy_loss.item():.4f}",
            consist=f"{consistency.item():.4f}",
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
                    f"self_gen_ratio={gen_ratio:.4%}"
                ),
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
    logger: TrainLogger | None = None,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total_policy_acc = 0.0
    total_consist_acc = 0.0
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
    for step, batch in enumerate(pbar, start=1):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            rationale_mask=batch["rationale_mask"],
        )

        use_self_generated = should_use_self_generated_policy()
        if use_self_generated:
            policy_logits = self_generated_policy_logits(
                model,
                tokenizer,
                batch,
                start_id=start_id,
                end_id=end_id,
                max_new_tokens=POLICY_GEN_MAX_NEW_TOKENS,
                temperature=POLICY_GEN_TEMPERATURE,
                detach_backbone=POLICY_GEN_DETACH_BACKBONE,
                teacher_policy_logits=outputs.policy_logits,
            )
            self_gen_batches += 1
        else:
            policy_logits = outputs.policy_logits

        loss, lm_loss, policy_loss, consistency, lm_decode_indices, valid = combined_loss(
            outputs.logits,
            policy_logits,
            batch["labels"],
            batch["target"],
            batch["input_ids"],
            rationale_start_id=start_id,
            tokenizer=tokenizer,
            policy_weight=POLICY_LOSS_WEIGHT,
            consistency_weight=CONSISTENCY_LOSS_WEIGHT,
        )

        optimizer.zero_grad()
        loss.backward()
        if GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                GRAD_CLIP,
            )
        optimizer.step()

        acc = token_accuracy(outputs.logits, batch["labels"])
        policy_acc = policy_accuracy(policy_logits, batch["target"])
        consist_acc = consistency_accuracy(policy_logits, lm_decode_indices, valid)
        total_loss += loss.item()
        total_acc += acc
        total_policy_acc += policy_acc
        total_consist_acc += consist_acc
        total_batches += 1

        avg_loss = total_loss / total_batches
        avg_acc = total_acc / total_batches
        avg_policy_acc = total_policy_acc / total_batches
        avg_consist_acc = total_consist_acc / total_batches
        gen_ratio = self_gen_batches / total_batches
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            lm=f"{lm_loss.item():.4f}",
            policy=f"{policy_loss.item():.4f}",
            consist=f"{consistency.item():.4f}",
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
                    f"self_gen_ratio={gen_ratio:.4%}"
                ),
            )

    n = max(total_batches, 1)
    return total_loss / n, total_acc / n, total_policy_acc / n


def load_model_and_tokenizer(
    device: torch.device,
):
    load_kwargs: dict = {"trust_remote_code": True}
    if LOCAL_ONLY:
        load_kwargs["local_files_only"] = True

    if INIT_CHECKPOINT is not None and (INIT_CHECKPOINT / "meta.json").is_file():
        # 从已保存的 RationaleDualHeadLLM 检查点恢复（保留 policy head 权重）
        model, tokenizer = load_rationale_checkpoint(
            INIT_CHECKPOINT,
            device=device,
            **load_kwargs,
        )
        model.train()
    else:
        model_path = str(INIT_CHECKPOINT) if INIT_CHECKPOINT is not None else MODEL
        model, tokenizer = load_rationale_dual_head(
            model_path,
            rationale_tokens=RATIONALE_TOKENS,
            device=device,
            **load_kwargs,
        )

    if TRAINING_STAGE == 1:
        freeze_rationale_backbone(model)
    else:
        apply_lora_to_backbone(model)

    return model, tokenizer


def apply_lora_to_backbone(model) -> None:
    """阶段二：给 backbone 挂 LoRA 适配器——基座权重冻结，只训练新增的 LoRA A/B
    （以及 LORA_MODULES_TO_SAVE 中列出的模块，默认包含 lm_head）。"""
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        modules_to_save=LORA_MODULES_TO_SAVE or None,
        task_type="CAUSAL_LM",
    )
    model.causal_lm = get_peft_model(model.causal_lm, lora_config)
    model._backbone_frozen = False
    model.causal_lm.print_trainable_parameters()


def merge_lora_into_backbone(model) -> None:
    """把 LoRA 增量合并回稠密权重，还原成普通 causal_lm，保证 checkpoint 格式与推理脚本兼容。"""
    if isinstance(model.causal_lm, PeftModel):
        model.causal_lm = model.causal_lm.merge_and_unload()
        model.encoder = get_causal_lm_encoder(model.causal_lm)


def save_checkpoint(model, tokenizer, output_dir: Path, tag: str) -> None:
    ckpt_dir = output_dir / tag
    merge_lora_into_backbone(model)
    # meta.json 中的 base_model 必须始终是可直接 AutoModelForCausalLM.from_pretrained 的
    # 原始预训练模型（用于重建骨架结构），实际权重全部来自 rationale_dual_head.pt 的 state_dict；
    # 不能写成上一阶段的 checkpoint 目录（那里没有标准 HF 权重文件，会导致后续加载失败）。
    save_rationale_checkpoint(
        model,
        tokenizer,
        ckpt_dir,
        base_model=MODEL,
    )


def main() -> None:
    torch.manual_seed(SEED)

    if TRAINING_STAGE == 2 and not (INIT_CHECKPOINT / "meta.json").is_file():
        raise FileNotFoundError(
            f"TRAINING_STAGE=2 需要先跑完阶段一并生成 {INIT_CHECKPOINT}（或修改 "
            "STAGE1_OUTPUT_DIR / INIT_CHECKPOINT 指向已有的阶段一 checkpoint）。"
        )

    device = torch.device(
        DEVICE if DEVICE else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, tokenizer = load_model_and_tokenizer(device)
    start_id = tokenizer.convert_tokens_to_ids(RATIONALE_START)
    end_id = tokenizer.convert_tokens_to_ids(RATIONALE_END)

    samples = load_sft_samples(DATA_DIR)
    if not samples:
        raise RuntimeError(
            f"在 {DATA_DIR} 中未找到含 explanation、state 与 action 的训练样本。"
        )

    dataset = SFTDataset(samples, tokenizer, max_length=MAX_LENGTH)

    if VAL_RATIO > 0:
        val_size = max(1, int(len(dataset) * VAL_RATIO))
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(SEED),
        )
    else:
        train_dataset = dataset
        val_dataset = None

    collate_fn = partial(collate_sft_batch, pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)
        if val_dataset is not None
        else None
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
    )

    logger = TrainLogger("SFT")
    logger.info(f"device={device}")
    logger.info(
        f"samples={len(dataset)} train={len(train_dataset)} "
        f"val={len(val_dataset) if val_dataset else 0}"
    )
    logger.info(
        f"batch_size={BATCH_SIZE} train_batches={len(train_loader)} "
        f"val_batches={len(val_loader) if val_loader else 0}"
    )
    logger.info(f"epochs={EPOCHS} lr={LR} model={MODEL}")
    logger.info(f"training_stage={TRAINING_STAGE} init_checkpoint={INIT_CHECKPOINT} grad_clip={GRAD_CLIP}")
    if TRAINING_STAGE == 2:
        logger.info(
            f"lora_r={LORA_R} lora_alpha={LORA_ALPHA} lora_dropout={LORA_DROPOUT} "
            f"lora_target_modules={LORA_TARGET_MODULES} lora_modules_to_save={LORA_MODULES_TO_SAVE}"
        )
    logger.info(f"special_tokens={RATIONALE_TOKENS}")
    logger.info(
        f"policy_loss_weight={POLICY_LOSS_WEIGHT} "
        f"consistency_loss_weight={CONSISTENCY_LOSS_WEIGHT}"
    )
    logger.info(
        f"policy_self_gen_ratio={POLICY_SELF_GEN_RATIO} "
        f"policy_gen_max_new_tokens={POLICY_GEN_MAX_NEW_TOKENS} "
        f"policy_gen_temperature={POLICY_GEN_TEMPERATURE} "
        f"policy_gen_detach_backbone={POLICY_GEN_DETACH_BACKBONE}"
    )

    stage_desc = (
        "阶段一：冻结 backbone，训练 pooler+policy_head+lm_head"
        if TRAINING_STAGE == 1
        else f"阶段二：LoRA 微调（从 {INIT_CHECKPOINT} 续训）"
    )
    print(f"设备: {device}")
    print(f"训练阶段: TRAINING_STAGE={TRAINING_STAGE} | {stage_desc}")
    print(f"样本数: {len(dataset)} (训练 {len(train_dataset)}, 验证 {len(val_dataset) if val_dataset else 0})")
    print(f"批大小: {BATCH_SIZE} | 训练批数: {len(train_loader)} | 验证批数: {len(val_loader) if val_loader else 0}")
    print(f"特殊 token: {RATIONALE_TOKENS}")
    print(f"日志文件: {logger.path}")

    final_train_loss = 0.0
    final_train_acc = 0.0
    final_train_policy_acc = 0.0
    final_val_loss: float | None = None
    final_val_acc: float | None = None
    final_val_policy_acc: float | None = None

    epoch_pbar = tqdm(
        range(1, EPOCHS + 1),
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
            total_epochs=EPOCHS,
            lr=LR,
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
                total_epochs=EPOCHS,
                logger=logger,
            )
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
            )
            logger.log_epoch(
                epoch=epoch,
                total_epochs=EPOCHS,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
                extra=(
                    f"train_policy_acc={train_policy_acc:.4%} "
                    f"val_policy_acc={val_policy_acc:.4%}"
                ),
            )
            tqdm.write(
                f"Epoch {epoch}/{EPOCHS} 完成 | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.2%} "
                f"train_policy_acc={train_policy_acc:.2%} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.2%} "
                f"val_policy_acc={val_policy_acc:.2%}"
            )
        else:
            epoch_pbar.set_postfix(
                train_loss=f"{train_loss:.4f}",
                train_acc=f"{train_acc:.2%}",
                train_policy_acc=f"{train_policy_acc:.2%}",
            )
            logger.log_epoch(
                epoch=epoch,
                total_epochs=EPOCHS,
                train_loss=train_loss,
                train_acc=train_acc,
                extra=f"train_policy_acc={train_policy_acc:.4%}",
            )
            tqdm.write(
                f"Epoch {epoch}/{EPOCHS} 完成 | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.2%} "
                f"train_policy_acc={train_policy_acc:.2%}"
            )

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
        ),
    )
    save_checkpoint(model, tokenizer, OUTPUT_DIR, "final")
    print(f"模型已保存到 {OUTPUT_DIR / 'final'}")


if __name__ == "__main__":
    main()
