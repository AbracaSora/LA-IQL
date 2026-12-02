"""训练数据集：从 data/*.json 加载 BC / IQL / SFT 样本。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from iqlearning.actions import (
    END_INDEX,
    ROLES,
    SYMBOL_NAMES,
    SYMBOLS,
    action_text_to_index,
    action_to_label,
    index_to_action,
    parse_action_text,
)
from iqlearning.model import POLICY_DIM


def format_state(state: dict) -> str:
    """将 state 序列化为模型输入文本。"""
    lines = ["[对话]"]
    for utterance in state.get("text", []):
        lines.append(utterance)

    lines.append("[历史动作]")
    history = state.get("action_history", [])
    if history:
        for role, symbol in history[-5:]:
            lines.append(f"{role}:{SYMBOL_NAMES.get(symbol, symbol)}")
    else:
        lines.append("无")

    return "\n".join(lines)


def load_samples(data_dir: str | Path, *, require_next_state: bool = False) -> list[dict]:
    """加载 data 目录下全部 JSON 样本，跳过 action 为空的条目。"""
    root = Path(data_dir)
    samples: list[dict] = []

    for path in sorted(root.glob("*.json")):
        with path.open(encoding="utf-8") as f:
            records = json.load(f)
        for record in records:
            if not record.get("action"):
                continue
            if require_next_state and not record.get("next_state"):
                continue
            samples.append(record)

    return samples


def _encode_text(tokenizer, text: str, *, max_length: int) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors="pt",
    )
    if encoded["input_ids"].numel() == 0:
        encoded = tokenizer(
            tokenizer.pad_token or tokenizer.eos_token,
            return_tensors="pt",
        )
    return {
        "input_ids": encoded["input_ids"].squeeze(0),
        "attention_mask": encoded["attention_mask"].squeeze(0),
    }


def _encode_state(tokenizer, state: dict, *, max_length: int) -> dict[str, torch.Tensor]:
    return _encode_text(tokenizer, format_state(state), max_length=max_length)


class BCDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        tokenizer,
        *,
        max_length: int = 512,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        encoded = _encode_state(
            self.tokenizer,
            sample["state"],
            max_length=self.max_length,
        )
        target = torch.tensor(action_to_label(sample["action"]), dtype=torch.long)

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "target": target,
        }


class IQLDataset(Dataset):
    """IQL 训练数据集：state / next_state -> action。"""

    def __init__(
        self,
        samples: list[dict],
        tokenizer,
        *,
        max_length: int = 512,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        state = _encode_state(
            self.tokenizer,
            sample["state"],
            max_length=self.max_length,
        )
        next_state = _encode_state(
            self.tokenizer,
            sample["next_state"],
            max_length=self.max_length,
        )
        target = torch.tensor(action_to_label(sample["action"]), dtype=torch.long)
        explanation = sample.get("explanation", "")
        has_explanation = isinstance(explanation, str) and bool(explanation.strip())
        expl_text = explanation if has_explanation else (self.tokenizer.pad_token or "")
        expl_encoded = _encode_text(
            self.tokenizer,
            expl_text,
            max_length=self.max_length,
        )

        return {
            "input_ids": state["input_ids"],
            "attention_mask": state["attention_mask"],
            "next_input_ids": next_state["input_ids"],
            "next_attention_mask": next_state["attention_mask"],
            "expl_input_ids": expl_encoded["input_ids"],
            "expl_attention_mask": expl_encoded["attention_mask"],
            "target": target,
            "has_explanation": torch.tensor(has_explanation, dtype=torch.float),
        }


def _pad_sequences(
    batch: list[dict],
    keys: tuple[str, str],
    *,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    id_key, mask_key = keys
    max_len = max(item[id_key].size(0) for item in batch)

    input_ids = []
    attention_mask = []

    for item in batch:
        pad_len = max_len - item[id_key].size(0)
        input_ids.append(
            torch.cat(
                [
                    item[id_key],
                    torch.full((pad_len,), pad_token_id, dtype=torch.long),
                ]
            )
        )
        attention_mask.append(
            torch.cat(
                [
                    item[mask_key],
                    torch.zeros(pad_len, dtype=torch.long),
                ]
            )
        )

    return torch.stack(input_ids), torch.stack(attention_mask)


RATIONALE_START = "<Rationale>"
RATIONALE_END = "</Rationale>"
ACTION_START = "<Action>"
ACTION_END = "</Action>"
SFT_SPECIAL_TOKENS = [RATIONALE_START, RATIONALE_END, ACTION_START, ACTION_END]
SFT_PROMPT_GUIDE = "请解释在当前语境下，应当什么动作，为什么？"


def format_action_space_system() -> str:
    """SFT system 段：列出可选角色、认知符号与 END。"""
    symbol_lines = [
        f"- {symbol}（{SYMBOL_NAMES[symbol]}）" for symbol in SYMBOLS
    ]
    role_text = "、".join(ROLES)
    return "\n".join(
        [
            "你是课堂对话策略模型。请根据当前对话与历史动作，说明应当采取的下一步动作及理由。",
            "",
            "下一步动作从下列动作空间中选择一种：",
            f"- 由「角色 + 认知符号」组成（角色为 {role_text}，配合以下 15 种认知符号之一）",
            f"- 或选择 END（{SYMBOL_NAMES['END']}）",
            "",
            "认知符号：",
            *symbol_lines,
            "",
            "角色与符号可自由组合，例如「学生:Pk」「老师:An」。",
            "输出必须严格使用以下格式，且不得添加其他文字：",
            "<Rationale>解释文本</Rationale><Action>角色:符号</Action>",
            "其中 Action 必须使用上方列出的原始符号（例如「学生:Pk」「老师:Ia」），结束时使用「END」。",
        ]
    )


def format_sft_user_content(state: dict) -> str:
    """SFT user 段：state 文本 + 引导提问句。"""
    return f"{format_state(state)}\n{SFT_PROMPT_GUIDE}"


def _supports_chat_template(tokenizer) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))


def format_sft_prompt(state: dict, *, tokenizer=None) -> str:
    """
    SFT 输入 prompt 文本。

    若提供 tokenizer 且其支持 chat_template，则用 system / user 消息格式；
    否则回退为带 [系统说明] 前缀的纯文本。
    """
    system = format_action_space_system()
    user = format_sft_user_content(state)
    if tokenizer is not None and _supports_chat_template(tokenizer):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"[系统说明]\n{system}\n\n{user}\n\n[助手回答]\n"


def encode_sft_prompt(
    tokenizer,
    state: dict,
    *,
    max_length: int,
) -> list[int]:
    """将 SFT prompt 编码为 token id 列表（含动作空间 system 段）。"""
    prompt_text = format_sft_prompt(state, tokenizer=tokenizer)
    return tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )["input_ids"]


def build_rationale_mask(
    input_ids: list[int] | torch.Tensor,
    *,
    rationale_start_id: int,
    rationale_end_id: int,
) -> list[bool]:
    """
    标记 <Rationale> ... </Rationale> 整块区域（含边界特殊 token）。
    该区域 hidden 用于 policy head 池化；rationale 与后续 Action 区域均参与 LM loss。
    """
    if isinstance(input_ids, torch.Tensor):
        ids = input_ids.tolist()
    else:
        ids = list(input_ids)

    mask = [False] * len(ids)
    in_rationale = False
    for i, token_id in enumerate(ids):
        if token_id == rationale_start_id:
            in_rationale = True
            mask[i] = True
            continue
        if token_id == rationale_end_id:
            mask[i] = True
            in_rationale = False
            continue
        if in_rationale:
            mask[i] = True
    return mask


def _action_content_span(
    input_ids: list[int],
    labels: list[int],
    *,
    action_start_id: int,
    action_end_id: int,
) -> tuple[int | None, int | None]:
    """Return the [start, end) token span enclosed by the Action tags."""
    action_start: int | None = None
    for i, lab in enumerate(labels):
        if lab == -100:
            continue
        if input_ids[i] == action_start_id:
            action_start = i + 1
            continue
        if action_start is not None and input_ids[i] == action_end_id:
            return action_start, i
    return None, None


def build_action_prefix_mask(
    input_ids: list[int] | torch.Tensor,
    labels: list[int] | torch.Tensor,
    *,
    action_start_id: int,
    action_end_id: int,
) -> list[bool]:
    """监督目标中 <Action> 与 </Action> 之间的动作标签 token。"""
    if isinstance(input_ids, torch.Tensor):
        ids = input_ids.tolist()
    else:
        ids = list(input_ids)
    if isinstance(labels, torch.Tensor):
        lab = labels.tolist()
    else:
        lab = list(labels)

    action_start, action_end = _action_content_span(
        ids,
        lab,
        action_start_id=action_start_id,
        action_end_id=action_end_id,
    )
    mask = [False] * len(ids)
    if action_start is None or action_end is None:
        return mask
    for i in range(action_start, action_end):
        mask[i] = True
    return mask


_ACTION_TEMPLATE_TOKEN_IDS: list[list[int]] | None = None


def get_action_template_token_ids(tokenizer) -> list[list[int]]:
    """31 种 format_action 文本的 token id 序列（缓存）。"""
    global _ACTION_TEMPLATE_TOKEN_IDS
    if _ACTION_TEMPLATE_TOKEN_IDS is None:
        _ACTION_TEMPLATE_TOKEN_IDS = [
            tokenizer(
                format_action([index_to_action(i)]),
                add_special_tokens=False,
            )["input_ids"]
            for i in range(POLICY_DIM)
        ]
    return _ACTION_TEMPLATE_TOKEN_IDS


def lm_action_class_logits_from_lm_head(
    lm_logits: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    action_start_id: int,
    action_end_id: int,
    tokenizer,
) -> torch.Tensor:
    """
    将 LM head 在 <Action> 区域的输出与各动作模板编码对齐，得到可微的31维class logits。
    等价于对 31 种「动作文本 → 编码」逐一打分（teacher-forced 位置对齐）。
    """
    batch_size = lm_logits.size(0)
    device = lm_logits.device
    dtype = lm_logits.dtype
    templates = get_action_template_token_ids(tokenizer)
    scores = torch.full((batch_size, POLICY_DIM), -1e4, device=device, dtype=dtype)

    log_probs = F.log_softmax(lm_logits.float(), dim=-1)

    for b in range(batch_size):
        row_ids = input_ids[b].tolist()
        row_labels = labels[b].tolist()
        action_start, action_end = _action_content_span(
            row_ids,
            row_labels,
            action_start_id=action_start_id,
            action_end_id=action_end_id,
        )
        if action_start is None or action_end is None:
            continue

        for class_idx, template_ids in enumerate(templates):
            total = 0.0
            valid = True
            for j, token_id in enumerate(template_ids):
                pred_pos = action_start - 1 + j
                target_pos = action_start + j
                if pred_pos < 0 or target_pos >= action_end:
                    valid = False
                    break
                total += log_probs[b, pred_pos, token_id]
            if valid:
                scores[b, class_idx] = total.to(dtype=dtype)

    return scores


def lm_action_index_from_decode(
    lm_logits: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    action_start_id: int,
    action_end_id: int,
    tokenizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对 <Action> 区域做 LM argmax 解码，再映射为31类索引（hard，仅用于监控）。
    返回 (indices [B], valid_mask [B])。
    """
    batch_size = lm_logits.size(0)
    device = lm_logits.device
    indices = torch.zeros(batch_size, dtype=torch.long, device=device)
    valid = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for b in range(batch_size):
        row_ids = input_ids[b].tolist()
        row_labels = labels[b].tolist()
        action_start, action_end = _action_content_span(
            row_ids,
            row_labels,
            action_start_id=action_start_id,
            action_end_id=action_end_id,
        )
        if action_start is None or action_end is None:
            continue
        if action_end <= action_start:
            continue

        pred_ids: list[int] = []
        for pos in range(action_start, action_end):
            pred_pos = pos - 1
            if pred_pos < 0:
                continue
            pred_ids.append(int(lm_logits[b, pred_pos].argmax().item()))

        action_text = tokenizer.decode(pred_ids, skip_special_tokens=False)
        idx = action_text_to_index(action_text)
        if idx is not None:
            indices[b] = idx
            valid[b] = True

    return indices, valid


def action_consistency_loss(
    lm_logits: torch.Tensor,
    policy_logits: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    tokenizer,
    lm_class_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    LM <Action> 区域 → 31维分布，与 policy logits 做 KL(p_LM || pi)。

    LM 分布在此项中停止梯度；LM head 通过 lm_action_class_loss 单独训练。

    返回 (loss, lm_decode_indices, valid_mask)。
    """
    action_start_id = tokenizer.convert_tokens_to_ids(ACTION_START)
    action_end_id = tokenizer.convert_tokens_to_ids(ACTION_END)
    if lm_class_logits is None:
        lm_class_logits = lm_action_class_logits_from_lm_head(
            lm_logits,
            input_ids,
            labels,
            action_start_id=action_start_id,
            action_end_id=action_end_id,
            tokenizer=tokenizer,
        )
    # This is a consistency regularizer, not a second route for policy
    # gradients to update the teacher distribution.  The LM head has its own
    # supervised action-classification loss in combined_loss().
    lm_target = F.softmax(lm_class_logits.float(), dim=-1).detach()
    log_policy = F.log_softmax(policy_logits.float(), dim=-1)
    per_sample = F.kl_div(log_policy, lm_target, reduction="none").sum(dim=-1)

    has_prefix = lm_class_logits.max(dim=-1).values > -1e3
    if has_prefix.any():
        loss = per_sample[has_prefix].mean()
    else:
        loss = policy_logits.sum() * 0.0

    lm_decode_indices, valid = lm_action_index_from_decode(
        lm_logits,
        input_ids,
        labels,
        action_start_id=action_start_id,
        action_end_id=action_end_id,
        tokenizer=tokenizer,
    )
    return loss, lm_decode_indices, valid


def format_action(action: list[list[str]]) -> str:
    if not action:
        return "（无）"
    first = action[0]
    if len(first) == 1 and first[0] == "END":
        return "END"
    if len(first) == 2:
        role, symbol = first
        return f"{role}:{symbol}"
    return str(first)


def format_rationale_target(action: list[list[str]], explanation: str) -> str:
    """将 explanation 与所选动作拼接为“先解释、后决策”的 SFT 监督目标。"""
    action_text = format_action(action)
    text = str(explanation).strip()
    return (
        f"{RATIONALE_START}{text}{RATIONALE_END}"
        f"{ACTION_START}{action_text}{ACTION_END}"
    )


_SFT_COMPLETION_PATTERN = re.compile(
    r"^<Rationale>([^<>]+)</Rationale><Action>([^<>\r\n]+)</Action>$",
    flags=re.DOTALL,
)


def parse_sft_completion(text: str) -> tuple[str, list[str]] | None:
    """严格解析 canonical SFT 输出；拒绝多余文本、嵌套标签和中文动作别名。"""
    match = _SFT_COMPLETION_PATTERN.fullmatch(str(text).strip())
    if match is None:
        return None
    rationale = match.group(1).strip()
    action_text = match.group(2).strip()
    if not rationale or rationale != match.group(1):
        return None
    action = parse_action_text(action_text)
    if action is None or format_action([action]) != action_text:
        return None
    return rationale, action


def load_sft_samples(data_dir: str | Path) -> list[dict]:
    """加载 SFT 样本，并关联 TD 所需的下一条 rationale 标注。"""
    root = Path(data_dir)
    samples: list[dict] = []

    for path in sorted(root.glob("*.json")):
        with path.open(encoding="utf-8") as f:
            records = json.load(f)
        for index, record in enumerate(records):
            explanation = record.get("explanation")
            if not explanation or not str(explanation).strip():
                continue
            if not record.get("state"):
                continue
            if not record.get("action"):
                continue
            sample = dict(record)
            sample["_next_sft_sample"] = None
            if action_to_label(record["action"]) != END_INDEX and index + 1 < len(records):
                next_record = records[index + 1]
                next_explanation = next_record.get("explanation")
                if (
                    next_explanation
                    and str(next_explanation).strip()
                    and next_record.get("state") == record.get("next_state")
                    and next_record.get("action")
                ):
                    sample["_next_sft_sample"] = next_record
            samples.append(sample)

    return samples


class SFTDataset(Dataset):
    """SFT：监督完整的 <Rationale>...</Rationale><Action>角色:符号</Action> 输出。"""

    def __init__(
        self,
        samples: list[dict],
        tokenizer,
        *,
        max_length: int = 512,
        include_td: bool = False,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_td = include_td

    def __len__(self) -> int:
        return len(self.samples)

    def _encode_sample(self, sample: dict) -> dict[str, torch.Tensor]:
        rationale_ids = self.tokenizer(
            str(sample["explanation"]).strip(),
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        prefix_ids = self.tokenizer(
            RATIONALE_START,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        suffix_ids = self.tokenizer(
            (
                f"{RATIONALE_END}{ACTION_START}"
                f"{format_action(sample['action'])}{ACTION_END}"
            ),
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        eos_id = self.tokenizer.eos_token_id
        eos_ids = [eos_id] if eos_id is not None else []

        # 只截断 rationale 内容，始终完整保留闭合标签、Action 文本和 EOS。
        required_len = len(prefix_ids) + len(suffix_ids) + len(eos_ids)
        if required_len >= self.max_length:
            raise ValueError(
                f"max_length={self.max_length} 无法容纳结构化 completion "
                f"（至少需要 {required_len + 1} 个 token）"
            )
        max_completion_len = max(self.max_length // 2, required_len)
        max_completion_len = min(max_completion_len, self.max_length - 1)
        rationale_budget = max_completion_len - required_len
        rationale_ids = rationale_ids[:rationale_budget]
        completion_ids = prefix_ids + rationale_ids + suffix_ids + eos_ids
        max_prompt_len = max(1, self.max_length - len(completion_ids))

        prompt_ids = encode_sft_prompt(
            self.tokenizer,
            sample["state"],
            max_length=max_prompt_len,
        )

        input_ids = prompt_ids + completion_ids

        prompt_len = len(prompt_ids)
        labels = [-100] * prompt_len + completion_ids

        attention_mask = [1] * len(input_ids)
        start_id = self.tokenizer.convert_tokens_to_ids(RATIONALE_START)
        end_id = self.tokenizer.convert_tokens_to_ids(RATIONALE_END)
        rationale_mask = build_rationale_mask(
            input_ids,
            rationale_start_id=start_id,
            rationale_end_id=end_id,
        )
        target = torch.tensor(action_to_label(sample["action"]), dtype=torch.long)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "rationale_mask": torch.tensor(rationale_mask, dtype=torch.bool),
            "target": target,
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        encoded = self._encode_sample(sample)
        if not self.include_td:
            return encoded

        done = action_to_label(sample["action"]) == END_INDEX
        next_sample = sample.get("_next_sft_sample")
        td_valid = done or next_sample is not None
        # Terminal transitions bootstrap from zero. Missing next rationales are
        # retained for SFT but excluded from TD instead of dropping the sample.
        next_encoded = self._encode_sample(next_sample or sample)
        encoded.update(
            {
                "next_input_ids": next_encoded["input_ids"],
                "next_attention_mask": next_encoded["attention_mask"],
                "next_labels": next_encoded["labels"],
                "next_rationale_mask": next_encoded["rationale_mask"],
                "done": torch.tensor(done, dtype=torch.bool),
                "td_valid": torch.tensor(td_valid, dtype=torch.bool),
            }
        )
        return encoded


def collate_sft_batch(batch: list[dict], *, pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].size(0) for item in batch)

    input_ids = []
    attention_mask = []
    labels = []
    rationale_mask = []
    targets = []

    for item in batch:
        pad_len = max_len - item["input_ids"].size(0)
        input_ids.append(
            torch.cat(
                [
                    item["input_ids"],
                    torch.full((pad_len,), pad_token_id, dtype=torch.long),
                ]
            )
        )
        attention_mask.append(
            torch.cat(
                [
                    item["attention_mask"],
                    torch.zeros(pad_len, dtype=torch.long),
                ]
            )
        )
        labels.append(
            torch.cat(
                [
                    item["labels"],
                    torch.full((pad_len,), -100, dtype=torch.long),
                ]
            )
        )
        rationale_mask.append(
            torch.cat(
                [
                    item["rationale_mask"],
                    torch.zeros(pad_len, dtype=torch.bool),
                ]
            )
        )
        targets.append(item["target"])

    collated = {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "labels": torch.stack(labels),
        "rationale_mask": torch.stack(rationale_mask),
        "target": torch.stack(targets),
    }
    if "next_input_ids" in batch[0]:
        next_input_ids, next_attention_mask = _pad_sequences(
            batch,
            ("next_input_ids", "next_attention_mask"),
            pad_token_id=pad_token_id,
        )
        next_max_len = next_input_ids.size(1)
        next_labels = []
        next_rationale_masks = []
        for item in batch:
            pad_len = next_max_len - item["next_rationale_mask"].size(0)
            next_labels.append(
                torch.cat([item["next_labels"], torch.full((pad_len,), -100, dtype=torch.long)])
            )
            next_rationale_masks.append(
                torch.cat(
                    [
                        item["next_rationale_mask"],
                        torch.zeros(pad_len, dtype=torch.bool),
                    ]
                )
            )
        collated.update(
            {
                "next_input_ids": next_input_ids,
                "next_attention_mask": next_attention_mask,
                "next_labels": torch.stack(next_labels),
                "next_rationale_mask": torch.stack(next_rationale_masks),
                "done": torch.stack([item["done"] for item in batch]),
                "td_valid": torch.stack([item["td_valid"] for item in batch]),
            }
        )
    return collated


def collate_bc_batch(batch: list[dict], *, pad_token_id: int) -> dict[str, torch.Tensor]:
    """按 batch 动态 padding。"""
    input_ids, attention_mask = _pad_sequences(
        batch,
        ("input_ids", "attention_mask"),
        pad_token_id=pad_token_id,
    )
    targets = torch.stack([item["target"] for item in batch])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "target": targets,
    }


def collate_iql_batch(batch: list[dict], *, pad_token_id: int) -> dict[str, torch.Tensor]:
    """IQL batch：分别对 state / next_state 动态 padding。"""
    input_ids, attention_mask = _pad_sequences(
        batch,
        ("input_ids", "attention_mask"),
        pad_token_id=pad_token_id,
    )
    next_input_ids, next_attention_mask = _pad_sequences(
        batch,
        ("next_input_ids", "next_attention_mask"),
        pad_token_id=pad_token_id,
    )
    expl_input_ids, expl_attention_mask = _pad_sequences(
        batch,
        ("expl_input_ids", "expl_attention_mask"),
        pad_token_id=pad_token_id,
    )
    targets = torch.stack([item["target"] for item in batch])
    has_explanation = torch.stack([item["has_explanation"] for item in batch])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "next_input_ids": next_input_ids,
        "next_attention_mask": next_attention_mask,
        "expl_input_ids": expl_input_ids,
        "expl_attention_mask": expl_attention_mask,
        "target": targets,
        "has_explanation": has_explanation,
    }


TEXT_WINDOW = 10
ACTION_WINDOW = 5


def window_state(
    state: dict,
    *,
    text_window: int = TEXT_WINDOW,
    action_window: int = ACTION_WINDOW,
) -> dict:
    """截断对话与动作历史窗口（推理 policy/角色 agent 可传入不同 window 参数）。"""
    text = list(state.get("text", []))
    history = [list(item) for item in state.get("action_history", [])]
    if len(text) > text_window:
        text = text[-text_window:]
    if len(history) > action_window:
        history = history[-action_window:]
    return {"text": text, "action_history": history}


def traj_to_transitions(traj: dict, initial_state: dict) -> list[dict]:
    """将模型 rollout 轨迹还原为 (state, action, next_state) 转移样本。"""
    text = list(traj["text"])
    actions = [list(item) for item in traj["actions"]]

    init_text = list(initial_state.get("text", []))
    init_history = [list(item) for item in initial_state.get("action_history", [])]
    n_init_text = len(init_text)
    n_init_history = len(init_history)

    generated_actions = actions[n_init_history:]
    samples: list[dict] = []
    cur_text = list(init_text)
    cur_history = [list(item) for item in init_history]

    for i, action in enumerate(generated_actions):
        if len(action) == 1 and action[0] == "END":
            break
        if n_init_text + i >= len(text):
            break

        state = window_state({"text": cur_text, "action_history": cur_history})
        utterance = text[n_init_text + i]
        cur_text = cur_text + [utterance]
        cur_history = cur_history + [action]
        next_state = window_state({"text": cur_text, "action_history": cur_history})

        samples.append(
            {
                "state": state,
                "action": [action],
                "next_state": next_state,
            }
        )

    return samples


def load_rollout_samples(
    traj_dir: str | Path,
    data_dir: str | Path,
) -> list[dict]:
    """从 traj/ 与对应 data/ 首条 state 加载模型 rollout 转移（ρ）。"""
    traj_root = Path(traj_dir)
    data_root = Path(data_dir)
    samples: list[dict] = []

    for traj_path in sorted(traj_root.glob("*.json")):
        data_path = data_root / traj_path.name
        if not data_path.is_file():
            continue

        with traj_path.open(encoding="utf-8") as f:
            traj = json.load(f)
        with data_path.open(encoding="utf-8") as f:
            records = json.load(f)
        if not records:
            continue

        initial_state = records[0].get("state")
        if not initial_state:
            continue

        samples.extend(traj_to_transitions(traj, initial_state))

    return samples


def load_initial_samples(expert_samples: list[dict]) -> list[dict]:
    """ρ0：课堂开头状态（start_no == 1）。"""
    return [sample for sample in expert_samples if sample.get("start_no") == 1]


class StateDataset(Dataset):
    """仅编码 state，用于 ρ0 或 ρ 的 V / margin 项。"""

    def __init__(
        self,
        samples: list[dict],
        tokenizer,
        *,
        max_length: int = 512,
        state_key: str = "state",
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.state_key = state_key

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoded = _encode_state(
            self.tokenizer,
            self.samples[idx][self.state_key],
            max_length=self.max_length,
        )
        return encoded


def collate_state_batch(batch: list[dict], *, pad_token_id: int) -> dict[str, torch.Tensor]:
    input_ids, attention_mask = _pad_sequences(
        batch,
        ("input_ids", "attention_mask"),
        pad_token_id=pad_token_id,
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
