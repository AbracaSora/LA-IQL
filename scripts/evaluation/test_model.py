"""加载 RationaleDualHeadLLM，并测试一个硬编码状态。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from iqlearning.actions import index_to_action
from iqlearning.data import (
    ACTION_END,
    ACTION_START,
    RATIONALE_END,
    RATIONALE_START,
    build_rationale_mask,
    format_sft_prompt,
)
from iqlearning.model import load_rationale_checkpoint


# ============================ 测试配置 ============================

CHECKPOINT = Path("checkpoints/sft_stage2_4/final")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_NEW_TOKENS = 256
MAX_RATIONALE_TOKENS = 192
MAX_ACTION_TOKENS = 48
TEMPERATURE = 0.0
LOCAL_FILES_ONLY = False

# 在这里直接修改需要输入模型的状态。
STATE: dict[str, Any] = {
    "text": [
        "老师：三角形的内角和是多少度？",
        "学生：三角形的内角和是180度。",
    ],
    "action_history": [
        ["老师", "Ipk"],
        ["学生", "Pk"],
    ],
}


@torch.inference_mode()
def generate_completion(
    model,
    tokenizer,
    state: dict[str, Any],
    device: torch.device,
    *,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, torch.Tensor, torch.Tensor]:
    prompt = format_sft_prompt(state, tokenizer=tokenizer)
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=512,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    # 与训练目标保持一致，显式以 <Rationale> 开始生成。
    start_ids = tokenizer(
        RATIONALE_START,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].to(device)
    input_ids = torch.cat((input_ids, start_ids), dim=1)
    attention_mask = torch.cat(
        (
            attention_mask,
            torch.ones_like(start_ids, dtype=attention_mask.dtype),
        ),
        dim=1,
    )
    generated_start = input_ids.size(1) - start_ids.size(1)

    structure_tokens = [
        RATIONALE_START,
        RATIONALE_END,
        ACTION_START,
        ACTION_END,
    ]
    structure_ids: dict[str, int] = {}
    for token in structure_tokens:
        token_ids = tokenizer(token, add_special_tokens=False)["input_ids"]
        if len(token_ids) != 1:
            raise RuntimeError(
                f"结构 token {token!r} 必须编码为单个 token，实际为 {token_ids}。"
                "请使用注册了全部四个结构 token 的新 checkpoint。"
            )
        structure_ids[token] = token_ids[0]

    eos_id = tokenizer.eos_token_id
    phase = "rationale"
    rationale_tokens = 0
    action_tokens = 0

    for _ in range(max_new_tokens):
        forced_id: int | None = None
        if phase == "rationale" and rationale_tokens >= MAX_RATIONALE_TOKENS:
            forced_id = structure_ids[RATIONALE_END]
        elif phase == "before_action":
            forced_id = structure_ids[ACTION_START]
        elif phase == "action" and action_tokens >= MAX_ACTION_TOKENS:
            forced_id = structure_ids[ACTION_END]

        if forced_id is not None:
            next_id = torch.tensor([[forced_id]], dtype=torch.long, device=device)
        else:
            outputs = model.causal_lm(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            next_logits = outputs.logits[:, -1, :].float()

            # 完整生成 </Rationale><Action>...</Action> 前禁止提前结束或越级标签。
            banned_ids: list[int] = []
            if eos_id is not None:
                banned_ids.append(eos_id)
            if phase == "rationale":
                banned_ids.extend(
                    [
                        structure_ids[RATIONALE_START],
                        structure_ids[ACTION_START],
                        structure_ids[ACTION_END],
                    ]
                )
            elif phase == "action":
                banned_ids.extend(
                    [
                        structure_ids[RATIONALE_START],
                        structure_ids[RATIONALE_END],
                        structure_ids[ACTION_START],
                    ]
                )
            next_logits[:, banned_ids] = float("-inf")

            if temperature > 0:
                probabilities = torch.softmax(next_logits / temperature, dim=-1)
                next_id = torch.multinomial(probabilities, num_samples=1)
            else:
                next_id = next_logits.argmax(dim=-1, keepdim=True)

        input_ids = torch.cat((input_ids, next_id), dim=1)
        attention_mask = torch.cat(
            (
                attention_mask,
                torch.ones_like(next_id, dtype=attention_mask.dtype),
            ),
            dim=1,
        )

        token_id = int(next_id.item())
        if phase == "rationale":
            if token_id == structure_ids[RATIONALE_END]:
                phase = "before_action"
            else:
                rationale_tokens += 1
        elif phase == "before_action":
            phase = "action"
        elif phase == "action":
            if token_id == structure_ids[ACTION_END]:
                phase = "done"
            else:
                action_tokens += 1

        if phase == "done":
            break

    if phase != "done":
        raise RuntimeError(
            "MAX_NEW_TOKENS 太小，未能生成完整结构；请增大该硬编码配置。"
        )

    completion = tokenizer.decode(
        input_ids[0, generated_start:],
        skip_special_tokens=False,
    ).strip()
    return completion, input_ids, attention_mask


@torch.inference_mode()
def get_action_logits(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    start_id = tokenizer.convert_tokens_to_ids(RATIONALE_START)
    end_id = tokenizer.convert_tokens_to_ids(RATIONALE_END)
    rationale_mask = torch.tensor(
        [
            build_rationale_mask(
                input_ids[0],
                rationale_start_id=start_id,
                rationale_end_id=end_id,
            )
        ],
        dtype=torch.bool,
        device=input_ids.device,
    )
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        rationale_mask=rationale_mask,
    )
    return outputs.policy_logits[0].float().cpu()


def action_name(index: int) -> str:
    return ":".join(index_to_action(index))


def main() -> None:
    if MAX_NEW_TOKENS <= 0:
        raise ValueError("MAX_NEW_TOKENS 必须大于 0")
    if TEMPERATURE < 0:
        raise ValueError("TEMPERATURE 不能小于 0")

    model, tokenizer = load_rationale_checkpoint(
        CHECKPOINT,
        device=DEVICE,
        trust_remote_code=True,
        local_files_only=LOCAL_FILES_ONLY,
    )
    model.eval()

    completion, input_ids, attention_mask = generate_completion(
        model,
        tokenizer,
        STATE,
        DEVICE,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
    )
    logits = get_action_logits(
        model,
        tokenizer,
        input_ids,
        attention_mask,
    )

    print("=== Rationale + Action 文本输出 ===")
    print(completion)
    print("\n=== Action logits 输出 ===")
    for index, logit in enumerate(logits.tolist()):
        print(f"{index:2d}  {action_name(index):<12}  {logit:.6f}")

    best_index = int(logits.argmax().item())
    print(f"\nargmax action: {action_name(best_index)} (index={best_index})")


if __name__ == "__main__":
    main()
