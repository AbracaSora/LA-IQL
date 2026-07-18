"""检验 SFT 模型：使用自定义 prompt 观察完整 completion 生成与 policy 分类结果。"""

from __future__ import annotations

import re
from pathlib import Path

import torch

from iqlearning.actions import index_to_action
from iqlearning.data import (
    RATIONALE_END,
    RATIONALE_START,
    RATIONALE_TOKENS,
    build_rationale_mask,
    format_action,
    format_sft_prompt,
)
from iqlearning.model import (
    RationaleDualHeadLLM,
    load_rationale_checkpoint,
)

CHECKPOINT = Path("checkpoints/sft_stage2_1/final")
DEVICE = None
LOCAL_ONLY = False
MAX_LENGTH = 512
MAX_NEW_TOKENS = 256
TEMPERATURE = 0

# 在此编写 state；prompt 由 format_sft_prompt 生成（含 system 动作空间说明）
TEST_STATE = {
    "text": [
        "学生：老师好。",
        "老师：同学们好，请坐。我们前面学了相似三角形的性质，请大家回顾一下我们所学的性质都有哪些？你来说。",
    ],
    "action_history": [
        ["学生", "Gu"],
        ["老师", "Pk"],
    ],
}


def load_sft_model(
    checkpoint: Path,
    device: torch.device,
) -> tuple[RationaleDualHeadLLM, object]:
    if not checkpoint.is_dir():
        raise FileNotFoundError(
            f"未找到 SFT checkpoint: {checkpoint}\n"
            "请先运行 sft.py 完成训练，或修改 CHECKPOINT 路径。"
        )

    model, tokenizer = load_rationale_checkpoint(
        checkpoint,
        device=device,
        trust_remote_code=True,
        local_files_only=LOCAL_ONLY,
    )
    return model, tokenizer


@torch.no_grad()
def _next_token_logits(
    model: RationaleDualHeadLLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    rationale_mask: torch.Tensor,
) -> torch.Tensor:
    """自回归下一步 logits（LM 用全序列 hidden；policy 仍仅池化 Rationale 区域）。"""
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        rationale_mask=rationale_mask,
    )
    return outputs.logits[:, -1, :]


@torch.no_grad()
def generate_completion(
    model: RationaleDualHeadLLM,
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
) -> tuple[str, torch.Tensor, torch.Tensor]:
    """自 prompt 末尾生成完整 completion（动作标签 + <Rationale>...</Rationale>）。"""
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LENGTH,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    start_id = tokenizer.convert_tokens_to_ids(RATIONALE_START)
    end_id = tokenizer.convert_tokens_to_ids(RATIONALE_END)
    eos_id = tokenizer.eos_token_id

    prompt_len = input_ids.shape[1]

    for _ in range(max_new_tokens):
        ids_list = input_ids[0].tolist()
        rationale_mask = torch.tensor(
            [build_rationale_mask(ids_list, rationale_start_id=start_id, rationale_end_id=end_id)],
            dtype=torch.bool,
            device=device,
        )
        next_logits = _next_token_logits(
            model, input_ids, attention_mask, rationale_mask
        )

        if temperature > 0:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            next_id = next_logits.argmax(dim=-1, keepdim=True)

        input_ids = torch.cat([input_ids, next_id], dim=1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)],
            dim=1,
        )

        token_id = next_id.item()
        if token_id == eos_id or token_id == end_id:
            break

    new_ids = input_ids[0, prompt_len:]
    generated = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
    return generated, input_ids, attention_mask


@torch.no_grad()
def predict_policy_action(
    model: RationaleDualHeadLLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    start_id: int,
    end_id: int,
    device: torch.device,
) -> tuple[int, str]:
    """对完整序列做 policy head 前向，返回预测动作索引与可读标签。"""
    ids_list = input_ids[0].tolist()
    rationale_mask = torch.tensor(
        [build_rationale_mask(ids_list, rationale_start_id=start_id, rationale_end_id=end_id)],
        dtype=torch.bool,
        device=device,
    )
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        rationale_mask=rationale_mask,
    )
    idx = outputs.policy_logits.argmax(dim=-1).item()
    label = format_action([index_to_action(idx)])
    return idx, label


def extract_rationale(text: str) -> str:
    """从生成文本中提取 <Rationale>...</Rationale> 内容。"""
    match = re.search(
        re.escape(RATIONALE_START) + r"(.*?)" + re.escape(RATIONALE_END),
        text,
        flags=re.DOTALL,
    )
    if match:
        return match.group(1).strip()
    if text.startswith(RATIONALE_START):
        return text[len(RATIONALE_START) :].strip()
    return text.strip()


def main() -> None:
    device = torch.device(
        DEVICE if DEVICE else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"设备: {device}")
    print(f"checkpoint: {CHECKPOINT}")
    print(f"生成参数: max_new_tokens={MAX_NEW_TOKENS} temperature={TEMPERATURE}")
    print()

    model, tokenizer = load_sft_model(CHECKPOINT, device)
    missing_tokens = [t for t in RATIONALE_TOKENS if t not in tokenizer.get_vocab()]
    if missing_tokens:
        print(f"警告: tokenizer 缺少特殊 token {missing_tokens}")
        print()

    start_id = tokenizer.convert_tokens_to_ids(RATIONALE_START)
    end_id = tokenizer.convert_tokens_to_ids(RATIONALE_END)

    prompt = format_sft_prompt(TEST_STATE, tokenizer=tokenizer)
    generated, input_ids, attention_mask = generate_completion(
        model,
        tokenizer,
        prompt,
        device,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
    )

    policy_idx, policy_label = predict_policy_action(
        model,
        input_ids,
        attention_mask,
        start_id=start_id,
        end_id=end_id,
        device=device,
    )

    print("=" * 72)
    print("【输入 prompt】")
    print(prompt)
    print("-" * 72)
    print("【模型输出】")
    print(generated)
    print("-" * 72)
    print("【解析 Rationale】")
    print(extract_rationale(generated) or "（未能解析）")
    print("-" * 72)
    print("【Policy 预测动作】")
    print(f"索引={policy_idx}  标签={policy_label}")
    print()


if __name__ == "__main__":
    main()
