"""Auxiliary metrics and generation checks used by SFT training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch

from iqlearning.data import (
    ACTION_END,
    ACTION_START,
    RATIONALE_END,
    RATIONALE_START,
    parse_sft_completion,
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


def extract_prompt_batch(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract prompts and left-pad them for batched generation."""
    batch_size, seq_len = input_ids.shape
    prompt_lens = []
    for index in range(batch_size):
        supervised = (labels[index] != -100).nonzero(as_tuple=True)[0]
        prompt_len = int(supervised[0].item()) if supervised.numel() > 0 else seq_len
        prompt_lens.append(max(prompt_len, 1))

    max_prompt_len = max(prompt_lens)
    left_ids = torch.full(
        (batch_size, max_prompt_len),
        pad_token_id,
        dtype=input_ids.dtype,
        device=input_ids.device,
    )
    left_mask = torch.zeros(
        (batch_size, max_prompt_len),
        dtype=attention_mask.dtype,
        device=input_ids.device,
    )
    for index, prompt_len in enumerate(prompt_lens):
        left_ids[index, max_prompt_len - prompt_len :] = input_ids[index, :prompt_len]
        left_mask[index, max_prompt_len - prompt_len :] = attention_mask[index, :prompt_len]
    return left_ids, left_mask


@dataclass(frozen=True)
class GenerationValidityMetrics:
    total: int
    valid: int
    structure_valid: int
    rationale_closed: int
    action_closed: int
    hit_length_limit: int
    degenerate: int
    invalid_examples: tuple[str, ...]

    @property
    def valid_rate(self) -> float:
        return self.valid / max(self.total, 1)

    @property
    def rationale_closed_rate(self) -> float:
        return self.rationale_closed / max(self.total, 1)

    @property
    def action_closed_rate(self) -> float:
        return self.action_closed / max(self.total, 1)

    @property
    def structure_valid_rate(self) -> float:
        return self.structure_valid / max(self.total, 1)

    @property
    def degeneration_rate(self) -> float:
        return self.degenerate / max(self.total, 1)


def has_repeated_token_pattern(token_ids: list[int]) -> bool:
    """Detect consecutive repetition of short token patterns."""
    for width, repeats in (
        (1, 8),
        (2, 4),
        (3, 4),
        (4, 4),
        (5, 4),
        (6, 4),
        (7, 4),
        (8, 4),
    ):
        span = width * repeats
        for start in range(0, len(token_ids) - span + 1):
            pattern = token_ids[start : start + width]
            if token_ids[start : start + span] == pattern * repeats:
                return True
    return False


@torch.no_grad()
def evaluate_generation_validity(
    model: Any,
    tokenizer: Any,
    dataloader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    sample_limit: int,
    max_new_tokens: int,
) -> GenerationValidityMetrics:
    """Measure unforced canonical-generation validity on a fixed dataset."""
    if sample_limit <= 0 or max_new_tokens <= 0:
        return GenerationValidityMetrics(0, 0, 0, 0, 0, 0, 0, ())

    model.eval()
    action_end_id = tokenizer.convert_tokens_to_ids(ACTION_END)
    stop_ids = list(
        dict.fromkeys(
            token_id
            for token_id in (action_end_id, tokenizer.eos_token_id)
            if token_id is not None
        )
    )
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise RuntimeError("tokenizer 必须定义 pad_token_id 或 eos_token_id")

    total = valid = structure_valid = rationale_closed = action_closed = 0
    hit_length_limit = degenerate = 0
    invalid_examples: list[str] = []
    for raw_batch in dataloader:
        remaining = sample_limit - total
        if remaining <= 0:
            break
        raw_batch = {
            key: value[:remaining].to(device) for key, value in raw_batch.items()
        }
        prompt_ids, prompt_mask = extract_prompt_batch(
            raw_batch["input_ids"],
            raw_batch["attention_mask"],
            raw_batch["labels"],
            pad_token_id=pad_token_id,
        )
        prompt_width = prompt_ids.size(1)
        generated = model.causal_lm.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=stop_ids,
            pad_token_id=pad_token_id,
        )

        for row in generated[:, prompt_width:]:
            suffix_ids: list[int] = []
            stopped = False
            for token_id in row.tolist():
                if token_id == action_end_id:
                    suffix_ids.append(token_id)
                    stopped = True
                    break
                if token_id == tokenizer.eos_token_id or token_id == pad_token_id:
                    stopped = True
                    break
                suffix_ids.append(token_id)
            completion = tokenizer.decode(
                suffix_ids,
                skip_special_tokens=False,
            ).strip()
            total += 1
            rationale_end_pos = completion.find(RATIONALE_END)
            rationale_ok = completion.startswith(RATIONALE_START) and rationale_end_pos > 0
            action_start_pos = completion.find(ACTION_START)
            action_end_pos = completion.find(ACTION_END)
            action_ok = (
                rationale_ok
                and action_start_pos == rationale_end_pos + len(RATIONALE_END)
                and action_end_pos > action_start_pos
            )
            is_structure_valid = parse_sft_completion(completion) is not None
            is_degenerate = has_repeated_token_pattern(suffix_ids)
            is_valid = is_structure_valid and not is_degenerate
            rationale_closed += int(rationale_ok)
            action_closed += int(action_ok)
            structure_valid += int(is_structure_valid)
            degenerate += int(is_degenerate)
            valid += int(is_valid)
            hit_length_limit += int(not stopped and len(row) >= max_new_tokens)
            if not is_valid and len(invalid_examples) < 3:
                invalid_examples.append(completion[:500])

    return GenerationValidityMetrics(
        total,
        valid,
        structure_valid,
        rationale_closed,
        action_closed,
        hit_length_limit,
        degenerate,
        tuple(invalid_examples),
    )
