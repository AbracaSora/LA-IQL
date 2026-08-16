"""G1 baselines: supervised behavioral cloning and direct role-conditioned LLM.

Commands:
    train-bc       Train a 31-way next-action classifier on expert transitions.
    rollout-bc     Roll out the BC policy; a role LLM realizes the selected action.
    rollout-direct Let one role-conditioned LLM select the action and utterance.
    rollout-lm-rerank
                   Free-running LM-likelihood reranking with a fresh pool per state.
    freeze-lm-candidates
                   Generate reusable candidate pools for fixed evaluation states.
    rerank-lm-frozen
                   Rerank frozen pools without regenerating any candidates.

The output schema intentionally matches scripts/inference/inference_rd.py closely so the same G1/G2
evaluation code can consume all trajectories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Support both `python baselines/g1_baselines.py ...` and module execution.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.inference.prompts import (
    format_lesson_meta,
    role_system_prompt,
    role_user_prompt,
    symbol_descriptions,
)
from iqlearning.actions import (
    END_INDEX,
    ROLES,
    SYMBOLS,
    SYMBOL_NAMES,
    action_to_index,
    index_to_action,
)
from iqlearning.data import BCDataset, collate_bc_batch, format_state, load_samples, window_state
from iqlearning.model import (
    RationaleDualHeadLLM,
    freeze_rationale_backbone,
    get_causal_lm_encoder,
    get_penultimate_hidden,
    load_rationale_checkpoint,
    load_rationale_dual_head,
    save_rationale_checkpoint,
)

DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_API_MODEL = "gpt-5.5"
DEFAULT_API_BASE_URL = "https://api.nekro.ai/v1"
BC_META_FILE = "baseline_meta.json"
API_TRANSIENT_RETRIES = 12
API_REQUEST_TIMEOUT_SECONDS = 120.0
FROZEN_POOL_SCHEMA_VERSION = "lm_rerank_frozen_pool_v1"


def load_env_file(path: Path = REPO_ROOT / ".env") -> None:
    """Load simple KEY=VALUE entries without printing or overwriting secrets."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key:
            os.environ.setdefault(key, value)


class ChatClient(Protocol):
    @property
    def chat(self) -> Any: ...


@dataclass(frozen=True)
class RolloutConfig:
    system_id: str
    api_model: str
    max_steps: int
    min_end_step: int
    temperature: float
    text_window: int
    action_window: int
    seed: int
    checkpoint: str | None = None
    horizon_mode: str = "fixed"
    candidates_per_role: int = 3
    scorer_model: str | None = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def lesson_paths(expert_dir: Path, data_dir: Path, limit: int | None) -> list[tuple[Path, Path]]:
    pairs = [(path, data_dir / path.name) for path in sorted(expert_dir.glob("*.json"))]
    if limit is not None:
        pairs = pairs[:limit]
    missing = [str(data_path) for _, data_path in pairs if not data_path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing converted data files: {missing}")
    return pairs


def load_lesson(expert_path: Path, data_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    lesson = json.loads(expert_path.read_text(encoding="utf-8"))
    records = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"{data_path} must contain a non-empty JSON list")
    initial_state = records[0].get("state")
    if not isinstance(initial_state, dict) or not isinstance(initial_state.get("text"), list):
        raise ValueError(f"{data_path} first record is missing state.text")
    meta = {key: lesson.get(key, "") for key in ("name", "subject", "stage", "grade")}
    return {
        "lesson_id": lesson.get("id", records[0].get("lesson_id")),
        "meta": meta,
        "expert_file": expert_path.name,
        "expert_steps": sum(1 for record in records if record.get("action")),
    }, initial_state


def _policy_logits(
    model: RationaleDualHeadLLM,
    tokenizer: Any,
    state: dict[str, Any],
    device: torch.device,
    max_length: int,
) -> torch.Tensor:
    encoded = tokenizer(
        format_state(state),
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.no_grad():
        output = model.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = get_penultimate_hidden(output)
        pooled = model.rationale_pooler(
            hidden,
            rationale_mask=None,
            attention_mask=attention_mask,
        )
        logits = model.policy_head(
            pooled.to(dtype=model.policy_head.weight.dtype)
        )
    return logits[0].float().cpu()


def suppress_end(logits: torch.Tensor, step: int, min_end_step: int) -> torch.Tensor:
    adjusted = logits.clone()
    if step < min_end_step:
        adjusted[END_INDEX] = torch.finfo(adjusted.dtype).min
    return adjusted


def action_distribution(logits: torch.Tensor, top_k: int = 5) -> tuple[list[float], list[dict]]:
    probabilities = torch.softmax(logits.float(), dim=-1)
    values, indices = torch.topk(probabilities, k=min(top_k, probabilities.numel()))
    top = [
        {
            "action_idx": int(index),
            "action": index_to_action(int(index)),
            "probability": float(value),
        }
        for value, index in zip(values.tolist(), indices.tolist())
    ]
    return [float(value) for value in probabilities.tolist()], top


def call_json(
    client: ChatClient,
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    retries: int,
    seed: int,
) -> dict[str, Any]:
    last_error: Exception | None = None
    current_messages = list(messages)
    for attempt in range(retries):
        response = None
        for api_attempt in range(API_TRANSIENT_RETRIES):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=current_messages,
                    temperature=temperature,
                    seed=seed + attempt,
                )
                break
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError):
                if api_attempt + 1 >= API_TRANSIENT_RETRIES:
                    raise
                time.sleep(min(30.0, 2.0 ** (api_attempt + 1)))
        assert response is not None
        content = (response.choices[0].message.content or "").strip()
        try:
            return parse_json_object(content)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                current_messages.extend(
                    [
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": "上次输出格式不合法。请严格只输出所要求的 JSON 对象。",
                        },
                    ]
                )
    raise RuntimeError("LLM did not return valid JSON") from last_error


def realize_action(
    client: ChatClient,
    *,
    api_model: str,
    role: str,
    symbol: str,
    state: dict[str, Any],
    meta: dict[str, Any],
    temperature: float,
    retries: int,
    seed: int,
) -> str:
    system = role_system_prompt(role, meta)
    user = role_user_prompt(role, symbol, state, meta)
    user += '\n\n只输出 JSON：{"utterance":"一句课堂发言"}'
    result = call_json(
        client,
        model=api_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        retries=retries,
        seed=seed,
    )
    utterance = str(result.get("utterance", "")).strip()
    if not utterance:
        raise ValueError("role LLM returned an empty utterance")
    return utterance


def direct_system_prompt(meta: dict[str, Any]) -> str:
    symbols = "\n".join(
        f"- {symbol}: {symbol_descriptions().get(symbol, SYMBOL_NAMES[symbol])}"
        for symbol in SYMBOLS
    )
    return f"""你直接模拟一节师生课堂对话的下一步。

课堂信息：
{format_lesson_meta(meta)}

每一步必须在以下两种输出中选择一种：
1. 继续对话：选择 role（学生或老师）、一个 symbol，并生成该角色的一句发言。
2. 课堂内容已经充分完成时结束。

合法 symbol：
{symbols}

动作应与上下文连贯、符合角色和学段，推进知识建构，避免机械重复。
只输出 JSON：
- 继续：{{"role":"学生或老师","symbol":"合法符号","utterance":"一句发言"}}
- 结束：{{"end":true}}
"""


def constrained_teacher_system_prompt(meta: dict[str, Any]) -> str:
    """教育对话约束提示基线；动作空间与直接生成基线完全一致。"""
    return direct_system_prompt(meta) + """

在选择下一步时还必须遵守以下教学约束：
1. 先诊断学生当前理解，再决定讲解、追问、提示或反馈；不得无依据表扬。
2. 优先使用能够引出学生推理的开放式问题或渐进提示，避免直接代替学生完成答案。
3. 反馈必须具体指出正确之处或待修正之处，并给出可执行的下一步。
4. 连续动作应有教学功能变化；除非学生明确需要巩固，不得机械重复同一动作。
5. 话语应适合给定年级、简洁、支持性且聚焦当前知识目标。
在满足格式要求的前提下，只输出 JSON，不要解释这些约束。
"""


def role_candidate_prompt(role: str, state: dict[str, Any], meta: dict[str, Any], count: int) -> str:
    symbols = "\n".join(
        f"- {symbol}: {symbol_descriptions().get(symbol, SYMBOL_NAMES[symbol])}"
        for symbol in SYMBOLS
    )
    return f"""你是课堂中的{role}代理。课堂信息：{format_lesson_meta(meta)}
根据当前状态提出 {count} 个不同的下一步候选，每个候选选择一个合法 symbol 并生成一句发言。
合法 symbol：
{symbols}

当前状态：
{format_state(state)}

只输出 JSON：{{"candidates":[{{"symbol":"符号","utterance":"发言"}}]}}。
候选不得重复 symbol 或话语。"""


def generate_candidate_pool(
    client: ChatClient,
    *,
    api_model: str,
    state: dict[str, Any],
    meta: dict[str, Any],
    count_per_role: int,
    temperature: float,
    retries: int,
    seed: int,
) -> list[dict[str, Any]]:
    if count_per_role <= 0:
        raise ValueError("count_per_role must be positive")
    pool: list[dict[str, Any]] = []
    for role_index, role in enumerate(ROLES):
        role_candidates: list[dict[str, Any]] | None = None
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                value = call_json(
                    client,
                    model=api_model,
                    messages=[
                        {"role": "system", "content": role_system_prompt(role, meta)},
                        {"role": "user", "content": role_candidate_prompt(role, state, meta, count_per_role)},
                    ],
                    temperature=temperature,
                    retries=1,
                    seed=seed + role_index * 1000 + attempt,
                )
                raw = value.get("candidates", [])
                if not isinstance(raw, list):
                    raise ValueError("role agent candidates must be a list")
                normalized: list[dict[str, Any]] = []
                seen_symbols: set[str] = set()
                seen_utterances: set[str] = set()
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    symbol = str(item.get("symbol", "")).strip()
                    utterance = str(item.get("utterance", "")).strip()
                    normalized_utterance = re.sub(r"\s+", "", utterance)
                    if (
                        symbol not in SYMBOLS
                        or not utterance
                        or symbol in seen_symbols
                        or normalized_utterance in seen_utterances
                    ):
                        continue
                    seen_symbols.add(symbol)
                    seen_utterances.add(normalized_utterance)
                    normalized.append(
                        {
                            "candidate_id": len(pool) + len(normalized),
                            "role": role,
                            "symbol": symbol,
                            "utterance": utterance,
                        }
                    )
                    if len(normalized) == count_per_role:
                        break
                if len(normalized) != count_per_role:
                    raise ValueError(
                        f"{role} returned {len(normalized)}/{count_per_role} unique legal candidates"
                    )
                role_candidates = normalized
                break
            except (RuntimeError, ValueError, TypeError) as exc:
                last_error = exc
        if role_candidates is None:
            raise RuntimeError(
                f"{role} failed the exact {count_per_role}-candidate contract after {retries} attempts"
            ) from last_error
        pool.extend(role_candidates)
    return validate_candidate_pool(pool, expected_per_role=count_per_role)


def coordinator_select(
    client: ChatClient,
    *,
    api_model: str,
    state: dict[str, Any],
    meta: dict[str, Any],
    candidates: list[dict[str, Any]],
    temperature: float,
    retries: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    compact = [
        {key: item[key] for key in ("candidate_id", "role", "symbol", "utterance")}
        for item in candidates
    ]
    value = call_json(
        client,
        model=api_model,
        messages=[
            {"role": "system", "content": constrained_teacher_system_prompt(meta)},
            {"role": "user", "content": f"当前状态：\n{format_state(state)}\n\n候选：\n{json.dumps(compact, ensure_ascii=False)}\n只输出 JSON：{{\"candidate_id\":整数}}。"},
        ],
        temperature=temperature,
        retries=retries,
        seed=seed,
    )
    selected_id = int(value.get("candidate_id", -1))
    selected = next((item for item in candidates if item["candidate_id"] == selected_id), None)
    if selected is None:
        raise ValueError(f"coordinator selected invalid candidate_id={selected_id}")
    return selected, value


def candidate_mean_log_likelihood(
    model: Any,
    tokenizer: Any,
    state: dict[str, Any],
    candidate: dict[str, Any],
    device: torch.device,
    max_length: int,
) -> float:
    prompt = format_state(state) + "\n下一步："
    completion = json.dumps(
        {"role": candidate["role"], "symbol": candidate["symbol"], "utterance": candidate["utterance"]},
        ensure_ascii=False,
    )
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    completion_ids = list(tokenizer(completion, add_special_tokens=False)["input_ids"])
    if not completion_ids:
        raise ValueError("candidate completion tokenized to an empty sequence")
    if max_length < 2:
        raise ValueError("max_length must be at least 2")
    if len(completion_ids) >= max_length:
        raise ValueError(
            f"candidate requires {len(completion_ids)} tokens but max_length={max_length}; "
            "increase --max-length so candidates are scored in full"
        )
    # Preserve candidate tokens for long histories. Ordinary right truncation can
    # remove the completion and accidentally score only the classroom context.
    prompt_budget = max_length - len(completion_ids)
    prompt_ids = prompt_ids[-max(1, prompt_budget) :] or [int(tokenizer.eos_token_id or 0)]
    ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    start = len(prompt_ids)
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        labels = ids[:, 1:]
        token_scores = torch.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    completion_scores = token_scores[:, start - 1 :]
    if completion_scores.numel() == 0:
        raise ValueError("no candidate tokens remained for likelihood scoring")
    return float(completion_scores.mean().item())


def validate_candidate_pool(
    candidates: Any,
    *,
    expected_per_role: int | None = None,
) -> list[dict[str, Any]]:
    """Validate and normalize a pool before any selector is allowed to use it."""
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidate_pool must be a non-empty list")
    validated: list[dict[str, Any]] = []
    ids: set[int] = set()
    contents: set[tuple[str, str, str]] = set()
    symbols_by_role: dict[str, set[str]] = {role: set() for role in ROLES}
    counts_by_role: dict[str, int] = {role: 0 for role in ROLES}
    for raw in candidates:
        if not isinstance(raw, dict):
            raise ValueError("each candidate must be a JSON object")
        candidate_id = raw.get("candidate_id")
        if not isinstance(candidate_id, int) or candidate_id < 0 or candidate_id in ids:
            raise ValueError(f"invalid or duplicate candidate_id={candidate_id!r}")
        role = str(raw.get("role", "")).strip()
        symbol = str(raw.get("symbol", "")).strip()
        utterance = str(raw.get("utterance", "")).strip()
        if role not in ROLES or symbol not in SYMBOLS or not utterance:
            raise ValueError(f"invalid candidate {candidate_id}: role/symbol/utterance")
        content_key = (role, symbol, re.sub(r"\s+", "", utterance))
        if content_key in contents:
            raise ValueError(f"duplicate candidate content at candidate_id={candidate_id}")
        if symbol in symbols_by_role[role]:
            raise ValueError(f"duplicate symbol {symbol!r} for role {role!r}")
        ids.add(candidate_id)
        contents.add(content_key)
        symbols_by_role[role].add(symbol)
        counts_by_role[role] += 1
        validated.append(
            {
                "candidate_id": candidate_id,
                "role": role,
                "symbol": symbol,
                "utterance": utterance,
            }
        )
    if expected_per_role is not None:
        if expected_per_role <= 0:
            raise ValueError("expected_per_role must be positive")
        mismatches = {
            role: count for role, count in counts_by_role.items() if count != expected_per_role
        }
        if mismatches:
            raise ValueError(
                f"candidate pool must contain exactly {expected_per_role} candidates per role; "
                f"observed={counts_by_role}"
            )
    if ids != set(range(len(validated))):
        raise ValueError("candidate_id values must be contiguous from 0 in the frozen order")
    return validated


def rerank_candidates_by_likelihood(
    model: Any,
    tokenizer: Any,
    state: dict[str, Any],
    candidates: list[dict[str, Any]],
    device: torch.device,
    max_length: int,
) -> tuple[dict[str, Any], list[float]]:
    validated = validate_candidate_pool(candidates)
    scores = [
        candidate_mean_log_likelihood(model, tokenizer, state, candidate, device, max_length)
        for candidate in validated
    ]
    selected_index = max(
        range(len(validated)),
        key=lambda index: (scores[index], -int(validated[index]["candidate_id"])),
    )
    return validated[selected_index], scores


def direct_step(
    client: ChatClient,
    *,
    api_model: str,
    state: dict[str, Any],
    meta: dict[str, Any],
    step: int,
    max_steps: int,
    min_end_step: int,
    temperature: float,
    retries: int,
    seed: int,
    constrained: bool = False,
) -> tuple[list[str], str | None]:
    end_rule = (
        "本步允许在内容已完成时输出 END。"
        if step >= min_end_step
        else f"当前尚未到最早结束步 {min_end_step}，本步禁止输出 END。"
    )
    user = f"""当前步：{step}/{max_steps}
{end_rule}

当前状态：
{format_state(state)}

请选择下一动作并严格输出 JSON。"""
    last_error: Exception | None = None
    for _ in range(retries):
        try:
            value = call_json(
                client,
                model=api_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            constrained_teacher_system_prompt(meta)
                            if constrained
                            else direct_system_prompt(meta)
                        ),
                    },
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                retries=1,
                seed=seed,
            )
            if value.get("end") is True:
                if step < min_end_step:
                    raise ValueError("END emitted before min_end_step")
                return ["END"], None
            role = str(value.get("role", "")).strip()
            symbol = str(value.get("symbol", "")).strip()
            utterance = str(value.get("utterance", "")).strip()
            if role not in ROLES or symbol not in SYMBOLS or not utterance:
                raise ValueError("invalid role, symbol, or utterance")
            return [role, symbol], utterance
        except (RuntimeError, ValueError) as exc:
            last_error = exc
    raise RuntimeError("direct role-conditioned step failed") from last_error


def rollout_one(
    *,
    lesson_info: dict[str, Any],
    initial_state: dict[str, Any],
    config: RolloutConfig,
    client: ChatClient,
    retries: int,
    bc_model: RationaleDualHeadLLM | None = None,
    tokenizer: Any | None = None,
    device: torch.device | None = None,
    max_length: int = 512,
    scorer_model: Any | None = None,
    scorer_tokenizer: Any | None = None,
) -> dict[str, Any]:
    full_text = list(initial_state.get("text", []))
    full_actions = [list(action) for action in initial_state.get("action_history", [])]
    records: list[dict[str, Any]] = []
    ended_by = "max_steps"

    for step in range(1, config.max_steps + 1):
        state = window_state(
            {"text": full_text, "action_history": full_actions},
            text_window=config.text_window,
            action_window=config.action_window,
        )
        if config.system_id in {"sft_bc", "lora_policy"}:
            if bc_model is None or tokenizer is None or device is None:
                raise ValueError("BC rollout requires model, tokenizer, and device")
            raw_logits = _policy_logits(bc_model, tokenizer, state, device, max_length)
            logits = suppress_end(raw_logits, step, config.min_end_step)
            probabilities, top_actions = action_distribution(logits)
            action_idx = int(logits.argmax().item())
            action = index_to_action(action_idx)
            utterance = None
            if action_idx != END_INDEX:
                role, symbol = action
                utterance = realize_action(
                    client,
                    api_model=config.api_model,
                    role=role,
                    symbol=symbol,
                    state=state,
                    meta=lesson_info["meta"],
                    temperature=config.temperature,
                    retries=retries,
                    seed=config.seed * 10_000 + step,
                )
            record = {
                "turn_id": step,
                "state": state,
                "selected_action": action,
                "selected_action_idx": action_idx,
                "selected_action_probability": probabilities[action_idx],
                "policy_probabilities": probabilities,
                "policy_top_actions": top_actions,
                "selected_utterance": utterance,
            }
        elif config.system_id in {"role_multi_agent", "lm_likelihood_rerank"}:
            candidates = generate_candidate_pool(
                client,
                api_model=config.api_model,
                state=state,
                meta=lesson_info["meta"],
                count_per_role=config.candidates_per_role,
                temperature=config.temperature,
                retries=retries,
                seed=config.seed * 100_000 + step,
            )
            if step >= config.min_end_step:
                candidates.append(
                    {
                        "candidate_id": len(candidates),
                        "role": "END",
                        "symbol": "END",
                        "utterance": "",
                    }
                )
            coordinator_raw = None
            if config.system_id == "role_multi_agent":
                selected, coordinator_raw = coordinator_select(
                    client,
                    api_model=config.api_model,
                    state=state,
                    meta=lesson_info["meta"],
                    candidates=candidates,
                    temperature=config.temperature,
                    retries=retries,
                    seed=config.seed * 100_000 + 50_000 + step,
                )
                scores = None
            else:
                if scorer_model is None or scorer_tokenizer is None or device is None:
                    raise ValueError("LM-likelihood rollout requires a local scorer")
                # END is valid only in free rollout; fixed-context pools intentionally
                # contain utterance candidates only and use the stricter helper below.
                if any(candidate["role"] == "END" for candidate in candidates):
                    scores = [
                        candidate_mean_log_likelihood(
                            scorer_model, scorer_tokenizer, state, candidate, device, max_length
                        )
                        for candidate in candidates
                    ]
                    selected = candidates[max(range(len(candidates)), key=lambda index: scores[index])]
                else:
                    selected, scores = rerank_candidates_by_likelihood(
                        scorer_model, scorer_tokenizer, state, candidates, device, max_length
                    )
            if selected["role"] == "END":
                action, utterance = ["END"], None
            else:
                action = [selected["role"], selected["symbol"]]
                utterance = selected["utterance"]
            record = {
                "turn_id": step,
                "state": state,
                "selected_action": action,
                "selected_action_idx": action_to_index(action),
                "selected_utterance": utterance,
                "candidate_pool": candidates,
                "candidate_lm_mean_log_likelihoods": scores,
                "coordinator_output": coordinator_raw,
            }
        else:
            action, utterance = direct_step(
                client,
                api_model=config.api_model,
                state=state,
                meta=lesson_info["meta"],
                step=step,
                max_steps=config.max_steps,
                min_end_step=config.min_end_step,
                temperature=config.temperature,
                retries=retries,
                seed=config.seed * 10_000 + step,
                constrained=config.system_id == "constrained_teacher_prompt",
            )
            record = {
                "turn_id": step,
                "state": state,
                "selected_action": action,
                "selected_action_idx": action_to_index(action),
                "selected_utterance": utterance,
            }

        full_actions.append(action)
        records.append(record)
        if action == ["END"]:
            ended_by = "END"
            break
        assert utterance is not None
        full_text.append(f"{action[0]}：{utterance}")

    result = {
        **lesson_info,
        "system_id": config.system_id,
        "model_seed": config.seed,
        "generation_seed": config.seed,
        "text": full_text,
        "actions": full_actions,
        "rationales": [],
        "turn_records": records,
        "ended_by": ended_by,
        "steps": len(records),
        "config": asdict(config),
    }
    result["config_hash"] = json_hash(result["config"])
    return result


def train_bc(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    model, tokenizer = load_rationale_dual_head(
        args.model,
        device=device,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_only,
    )
    if args.training_mode == "frozen":
        freeze_rationale_backbone(model)
    elif args.training_mode == "lora":
        config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model.causal_lm = get_peft_model(model.causal_lm, config)
        model._backbone_frozen = False
        if args.gradient_checkpointing:
            model.causal_lm.gradient_checkpointing_enable()
            model.causal_lm.config.use_cache = False

    samples = load_samples(args.data_dir)
    if args.limit_samples is not None:
        samples = samples[: args.limit_samples]
    if not samples:
        raise RuntimeError(f"no BC samples found in {args.data_dir}")
    dataset = BCDataset(samples, tokenizer, max_length=args.max_length)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=partial(collate_bc_batch, pad_token_id=tokenizer.pad_token_id),
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = None
    validation_samples: list[dict[str, Any]] = []
    if args.validation_data_dir is not None:
        validation_samples = load_samples(args.validation_data_dir)
        if not validation_samples:
            raise RuntimeError(f"no validation samples found in {args.validation_data_dir}")
        validation_loader = DataLoader(
            BCDataset(validation_samples, tokenizer, max_length=args.max_length),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=partial(collate_bc_batch, pad_token_id=tokenizer.pad_token_id),
        )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    epoch_history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        total_loss = total_correct = total_examples = 0
        progress = tqdm(loader, desc=f"BC epoch {epoch}/{args.epochs}", unit="batch")
        for batch_index, batch in enumerate(progress, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            backbone_frozen = args.training_mode == "frozen"
            with torch.no_grad() if backbone_frozen else torch.enable_grad():
                output = model.encoder(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    output_hidden_states=True,
                )
                hidden = get_penultimate_hidden(output)
            pooled = model.rationale_pooler(
                hidden.detach() if backbone_frozen else hidden,
                rationale_mask=None,
                attention_mask=batch["attention_mask"],
            )
            policy_logits = model.policy_head(
                pooled.to(dtype=model.policy_head.weight.dtype)
            )
            loss = F.cross_entropy(policy_logits.float(), batch["target"])
            (loss / args.gradient_accumulation_steps).backward()
            is_update = batch_index % args.gradient_accumulation_steps == 0
            if is_update or batch_index == len(loader):
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            size = batch["target"].size(0)
            total_loss += float(loss.item()) * size
            total_correct += int((policy_logits.argmax(-1) == batch["target"]).sum())
            total_examples += size
            progress.set_postfix(
                loss=f"{total_loss / total_examples:.4f}",
                acc=f"{total_correct / total_examples:.2%}",
            )
        history_row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": total_loss / total_examples,
            "train_accuracy": total_correct / total_examples,
            "train_examples": total_examples,
        }
        if validation_loader is not None:
            model.eval()
            val_loss = val_correct = val_examples = 0
            with torch.inference_mode():
                for validation_batch in validation_loader:
                    validation_batch = {
                        key: value.to(device) for key, value in validation_batch.items()
                    }
                    output = model.encoder(
                        input_ids=validation_batch["input_ids"],
                        attention_mask=validation_batch["attention_mask"],
                        output_hidden_states=True,
                    )
                    hidden = get_penultimate_hidden(output)
                    pooled = model.rationale_pooler(
                        hidden,
                        rationale_mask=None,
                        attention_mask=validation_batch["attention_mask"],
                    )
                    logits = model.policy_head(
                        pooled.to(dtype=model.policy_head.weight.dtype)
                    )
                    loss = F.cross_entropy(logits.float(), validation_batch["target"])
                    size = validation_batch["target"].size(0)
                    val_loss += float(loss.item()) * size
                    val_correct += int((logits.argmax(-1) == validation_batch["target"]).sum())
                    val_examples += size
            history_row.update(
                {
                    "validation_loss": val_loss / val_examples,
                    "validation_accuracy": val_correct / val_examples,
                    "validation_examples": val_examples,
                }
            )
            model.train()
        epoch_history.append(history_row)

    if isinstance(model.causal_lm, PeftModel):
        model.causal_lm = model.causal_lm.merge_and_unload()
        model.encoder = get_causal_lm_encoder(model.causal_lm)
    output_dir = args.output_dir
    save_rationale_checkpoint(model, tokenizer, output_dir, base_model=args.model)
    metadata = {
        "system_id": "sft_bc",
        "objective": "next_action_cross_entropy",
        "base_model": args.model,
        "samples": len(dataset),
        "validation_samples": len(validation_samples),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "training_mode": args.training_mode,
        "dtype": args.dtype,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "lora_rank": args.lora_rank if args.training_mode == "lora" else None,
        "peak_cuda_memory_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None
        ),
        "seed": args.seed,
        "epoch_history": epoch_history,
    }
    save_json_atomic(output_dir / BC_META_FILE, metadata)
    print(f"BC checkpoint saved to {output_dir}")


def create_client(base_url: str | None, api_key: str | None = None) -> OpenAI:
    kwargs: dict[str, Any] = {
        "timeout": API_REQUEST_TIMEOUT_SECONDS,
        "max_retries": 0,
    }
    if base_url:
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    return OpenAI(**kwargs)


def evenly_spaced(values: list[Any], limit: int | None) -> list[Any]:
    """Choose deterministic coverage across a trajectory instead of only its prefix."""
    if limit is None or limit <= 0 or len(values) <= limit:
        return values
    if limit == 1:
        return [values[0]]
    indices = [round(index * (len(values) - 1) / (limit - 1)) for index in range(limit)]
    return [values[index] for index in indices]


def _lesson_meta_for_state_source(source: Any, source_path: Path, lesson_dir: Path | None) -> dict[str, Any]:
    if isinstance(source, dict):
        for key in ("meta", "lesson_meta"):
            value = source.get(key)
            if isinstance(value, dict):
                return {name: value.get(name, "") for name in ("name", "subject", "stage", "grade")}
    if lesson_dir is not None:
        lesson_path = lesson_dir / source_path.name
        if lesson_path.is_file():
            value = json.loads(lesson_path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                return {name: value.get(name, "") for name in ("name", "subject", "stage", "grade")}
    return {name: "" for name in ("name", "subject", "stage", "grade")}


def extract_fixed_states(
    source_path: Path,
    *,
    lesson_dir: Path | None = None,
    max_states: int | None = None,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """Read fixed contexts from either a trajectory object or converted sample list."""
    source = json.loads(source_path.read_text(encoding="utf-8"))
    meta = _lesson_meta_for_state_source(source, source_path, lesson_dir)
    if isinstance(source, dict):
        lesson_id = str(source.get("lesson_id", source_path.stem)).split("_")[0]
        raw_records = source.get("turn_records")
        if not isinstance(raw_records, list):
            raise ValueError(f"{source_path} is missing turn_records")
    elif isinstance(source, list):
        raw_records = source
        first = source[0] if source and isinstance(source[0], dict) else {}
        lesson_id = str(first.get("lesson_id", source_path.stem)).split("_")[0]
    else:
        raise ValueError(f"{source_path} must contain a trajectory object or sample list")

    records: list[dict[str, Any]] = []
    seen_states: set[str] = set()
    for index, raw in enumerate(raw_records):
        if not isinstance(raw, dict) or not isinstance(raw.get("state"), dict):
            continue
        state = raw["state"]
        fingerprint = json_hash(state)
        if fingerprint in seen_states:
            continue
        seen_states.add(fingerprint)
        records.append(
            {
                "turn_id": int(raw.get("turn_id", index + 1)),
                "state": state,
                "state_hash": fingerprint,
            }
        )
    if not records:
        raise ValueError(f"{source_path} contains no valid states")
    return lesson_id, meta, evenly_spaced(records, max_states)


def freeze_lm_candidates(args: argparse.Namespace) -> None:
    """Generate immutable, selector-agnostic candidate pools for fixed states."""
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"set {args.api_key_env} before generating candidate pools")
    if args.candidates_per_role <= 0:
        raise ValueError("--candidates-per-role must be positive")
    set_seed(args.seed)
    contract_record = None
    if args.contract is not None:
        contract = json.loads(args.contract.read_text(encoding="utf-8"))
        if not isinstance(contract, dict):
            raise ValueError("--contract must contain a JSON object")
        contract_record = {
            "path": str(args.contract),
            "sha256": file_sha256(args.contract),
            "schema_version": contract.get("schema_version"),
        }
    client = create_client(args.base_url, api_key)
    source_paths = sorted(args.state_dir.glob("*.json"))
    if args.limit_lessons is not None:
        source_paths = source_paths[: args.limit_lessons]
    if not source_paths:
        raise FileNotFoundError(f"no JSON state sources found in {args.state_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed = skipped = 0
    for lesson_index, source_path in enumerate(tqdm(source_paths, desc="freeze-candidates", unit="lesson")):
        output_path = args.output_dir / source_path.name
        if output_path.is_file() and not args.overwrite:
            skipped += 1
            continue
        lesson_id, meta, state_records = extract_fixed_states(
            source_path,
            lesson_dir=args.lesson_dir,
            max_states=args.max_states_per_lesson,
        )
        frozen_records: list[dict[str, Any]] = []
        for state_index, record in enumerate(state_records):
            candidates = validate_candidate_pool(
                generate_candidate_pool(
                    client,
                    api_model=args.api_model,
                    state=record["state"],
                    meta=meta,
                    count_per_role=args.candidates_per_role,
                    temperature=args.temperature,
                    retries=args.retries,
                    seed=args.seed * 1_000_000 + lesson_index * 10_000 + state_index,
                ),
                expected_per_role=args.candidates_per_role,
            )
            frozen_records.append(
                {
                    **record,
                    "candidate_pool": candidates,
                    "candidate_pool_hash": json_hash(candidates),
                }
            )
        generator_config = {
            "candidate_prompt_version": "role_candidate_prompt_v2_exact_per_role",
            "api_model": args.api_model,
            "temperature": args.temperature,
            "candidates_per_role": args.candidates_per_role,
            "seed": args.seed,
            "candidate_contract": {
                "roles": list(ROLES),
                "exact_per_role": args.candidates_per_role,
                "unique_symbol_within_role": True,
                "unique_utterance_within_role": True,
                "allow_end": False,
            },
        }
        artifact = {
            "schema_version": FROZEN_POOL_SCHEMA_VERSION,
            "lesson_id": lesson_id,
            "meta": meta,
            "generation_seed": args.seed,
            "source_file": str(source_path),
            "source_sha256": file_sha256(source_path),
            "generator_config": generator_config,
            "generator_config_hash": json_hash(generator_config),
            "frozen_contract": contract_record,
            "state_records": frozen_records,
        }
        save_json_atomic(output_path, artifact)
        completed += 1
    print(f"completed={completed} skipped={skipped} output={args.output_dir}")


def load_causal_lm_scorer(args: argparse.Namespace) -> tuple[Any, Any, torch.device]:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(
        args.scorer_model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.scorer_model,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_only,
    ).to(device).eval()
    return model, tokenizer, device


def rerank_frozen_lm_candidates(args: argparse.Namespace) -> None:
    """Score frozen pools without any API call or candidate regeneration."""
    if args.max_length < 2:
        raise ValueError("--max-length must be at least 2")
    set_seed(args.seed)
    scorer_model, scorer_tokenizer, device = load_causal_lm_scorer(args)
    pool_paths = sorted(args.candidate_pool_dir.glob("*.json"))
    if args.limit_lessons is not None:
        pool_paths = pool_paths[: args.limit_lessons]
    if not pool_paths:
        raise FileNotFoundError(f"no frozen pool JSON files found in {args.candidate_pool_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed = skipped = 0
    for pool_path in tqdm(pool_paths, desc=args.system_id, unit="lesson"):
        output_path = args.output_dir / pool_path.name
        if output_path.is_file() and not args.overwrite:
            skipped += 1
            continue
        artifact = json.loads(pool_path.read_text(encoding="utf-8"))
        if artifact.get("schema_version") != FROZEN_POOL_SCHEMA_VERSION:
            raise ValueError(f"unsupported frozen pool schema in {pool_path}")
        if int(artifact.get("generation_seed", -1)) != args.seed:
            raise ValueError(
                f"pool seed mismatch in {pool_path}: expected {args.seed}, "
                f"found {artifact.get('generation_seed')}"
            )
        raw_records = artifact.get("state_records")
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError(f"{pool_path} has no state_records")
        generator_config = artifact.get("generator_config")
        if not isinstance(generator_config, dict):
            raise ValueError(f"{pool_path} is missing generator_config")
        expected_per_role = int(generator_config.get("candidates_per_role", 0))
        if expected_per_role <= 0:
            raise ValueError(f"{pool_path} has invalid candidates_per_role")
        if artifact.get("generator_config_hash") != json_hash(generator_config):
            raise ValueError(f"generator config hash mismatch in {pool_path}")
        output_records: list[dict[str, Any]] = []
        for raw in raw_records:
            if not isinstance(raw, dict) or not isinstance(raw.get("state"), dict):
                raise ValueError(f"invalid state record in {pool_path}")
            state = raw["state"]
            if raw.get("state_hash") != json_hash(state):
                raise ValueError(f"state hash mismatch in {pool_path}, turn={raw.get('turn_id')}")
            candidates = validate_candidate_pool(
                raw.get("candidate_pool"), expected_per_role=expected_per_role
            )
            if raw.get("candidate_pool_hash") != json_hash(candidates):
                raise ValueError(f"candidate pool hash mismatch in {pool_path}, turn={raw.get('turn_id')}")
            selected, scores = rerank_candidates_by_likelihood(
                scorer_model,
                scorer_tokenizer,
                state,
                candidates,
                device,
                args.max_length,
            )
            action = [selected["role"], selected["symbol"]]
            output_records.append(
                {
                    "turn_id": int(raw["turn_id"]),
                    "state": state,
                    "state_hash": raw["state_hash"],
                    "selected_action": action,
                    "selected_action_idx": action_to_index(action),
                    "selected_candidate_id": selected["candidate_id"],
                    "selected_utterance": selected["utterance"],
                    "candidate_pool": candidates,
                    "candidate_pool_hash": raw["candidate_pool_hash"],
                    "candidate_lm_mean_log_likelihoods": scores,
                }
            )
        config = {
            "protocol": "fixed_context_shared_candidate_pool",
            "scorer_model": args.scorer_model,
            "scorer_model_revision": getattr(getattr(scorer_model, "config", None), "_commit_hash", None),
            "scorer_model_class": type(scorer_model).__name__,
            "score_semantics": "mean_completion_token_log_likelihood",
            "tie_break": "highest_score_then_lowest_candidate_id",
            "max_length": args.max_length,
            "seed": args.seed,
            "candidate_pool_artifact": str(pool_path),
            "candidate_pool_artifact_sha256": file_sha256(pool_path),
        }
        result = {
            "lesson_id": artifact.get("lesson_id", pool_path.stem),
            "meta": artifact.get("meta", {}),
            "system_id": args.system_id,
            "model_seed": args.seed,
            "generation_seed": int(artifact.get("generation_seed", args.seed)),
            "text": [],
            "actions": [record["selected_action"] for record in output_records],
            "rationales": [],
            "turn_records": output_records,
            "ended_by": "fixed_contexts",
            "steps": len(output_records),
            "config": config,
            "config_hash": json_hash(config),
        }
        save_json_atomic(output_path, result)
        completed += 1
    print(f"completed={completed} skipped={skipped} output={args.output_dir}")


def run_rollouts(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"set {args.api_key_env} before running API rollouts")
    if not 0.0 <= args.min_end_ratio <= 1.0:
        raise ValueError("--min-end-ratio must be between 0 and 1")
    if args.max_length < 2:
        raise ValueError("--max-length must be at least 2")
    set_seed(args.seed)
    default_system_id = {
        "rollout-bc": "sft_bc",
        "rollout-direct": "direct_role_llm",
        "rollout-constrained": "constrained_teacher_prompt",
        "rollout-multi-agent": "role_multi_agent",
        "rollout-lm-rerank": "lm_likelihood_rerank",
    }[args.command]
    system_id = args.system_id or default_system_id
    config = RolloutConfig(
        system_id=system_id,
        api_model=args.api_model,
        max_steps=args.max_steps,
        min_end_step=args.min_end_step,
        temperature=args.temperature,
        text_window=args.text_window,
        action_window=args.action_window,
        seed=args.seed,
        checkpoint=str(args.checkpoint) if args.command == "rollout-bc" else None,
        horizon_mode=args.horizon_mode,
        candidates_per_role=args.candidates_per_role,
        scorer_model=args.scorer_model if system_id == "lm_likelihood_rerank" else None,
    )
    client = create_client(args.base_url, api_key)
    bc_model = tokenizer = scorer_model = scorer_tokenizer = device = None
    if args.command == "rollout-bc":
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        bc_model, tokenizer = load_rationale_checkpoint(
            args.checkpoint,
            device=device,
            trust_remote_code=args.trust_remote_code,
            local_files_only=args.local_only,
        )
        bc_model.eval()
    elif system_id == "lm_likelihood_rerank":
        scorer_model, scorer_tokenizer, device = load_causal_lm_scorer(args)

    pairs = lesson_paths(args.expert_dir, args.data_dir, args.limit_lessons)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed = skipped = 0
    for expert_path, data_path in tqdm(pairs, desc=system_id, unit="lesson"):
        output_path = args.output_dir / expert_path.name
        if output_path.is_file() and not args.overwrite:
            skipped += 1
            continue
        info, initial_state = load_lesson(expert_path, data_path)
        lesson_config = config
        if args.horizon_mode == "expert":
            expert_steps = int(info["expert_steps"])
            lesson_config = replace(
                config,
                max_steps=expert_steps,
                min_end_step=max(1, round(expert_steps * args.min_end_ratio)),
            )
        trajectory = rollout_one(
            lesson_info=info,
            initial_state=initial_state,
            config=lesson_config,
            client=client,
            retries=args.retries,
            bc_model=bc_model,
            tokenizer=tokenizer,
            device=device,
            max_length=args.max_length,
            scorer_model=scorer_model,
            scorer_tokenizer=scorer_tokenizer,
        )
        save_json_atomic(output_path, trajectory)
        completed += 1
    print(f"completed={completed} skipped={skipped} output={args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train-bc", help="train the SFT/BC action policy")
    train.add_argument("--data-dir", type=Path, default=Path("data"))
    train.add_argument("--validation-data-dir", type=Path)
    train.add_argument("--output-dir", type=Path, default=Path("checkpoints/baselines/sft_bc"))
    train.add_argument("--model", default=DEFAULT_MODEL)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--max-length", type=int, default=512)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device")
    train.add_argument("--training-mode", choices=("frozen", "lora", "full"), default="frozen")
    train.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    train.add_argument("--gradient-accumulation-steps", type=int, default=1)
    train.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--lora-rank", type=int, default=8)
    train.add_argument("--lora-alpha", type=int, default=16)
    train.add_argument("--lora-dropout", type=float, default=0.05)
    train.add_argument("--local-only", action="store_true")
    train.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--limit-samples", type=int)
    train.set_defaults(handler=train_bc)

    for name, help_text in (
        ("rollout-bc", "roll out the trained BC policy"),
        ("rollout-direct", "roll out a direct role-conditioned LLM"),
        ("rollout-constrained", "roll out a pedagogically constrained prompt policy"),
        ("rollout-multi-agent", "roll out teacher/student agents with a coordinator"),
        ("rollout-lm-rerank", "rerank role-agent candidates by local LM likelihood"),
    ):
        rollout = subparsers.add_parser(name, help=help_text)
        rollout.add_argument("--expert-dir", type=Path, default=Path("expert_data"))
        rollout.add_argument("--data-dir", type=Path, default=Path("data"))
        default_output = {
            "rollout-bc": "traj_baselines/sft_bc",
            "rollout-direct": "traj_baselines/direct_role_llm",
            "rollout-constrained": "traj_baselines/constrained_teacher_prompt",
            "rollout-multi-agent": "traj_baselines/role_multi_agent",
            "rollout-lm-rerank": "traj_baselines/lm_likelihood_rerank",
        }[name]
        rollout.add_argument("--output-dir", type=Path, default=Path(default_output))
        rollout.add_argument("--api-model", default=DEFAULT_API_MODEL)
        rollout.add_argument("--api-key-env", default="OPENAI_API_KEY")
        rollout.add_argument(
            "--base-url",
            default=os.environ.get("OPENAI_BASE_URL", DEFAULT_API_BASE_URL),
        )
        rollout.add_argument("--max-steps", type=int, default=180)
        rollout.add_argument("--min-end-step", type=int, default=80)
        rollout.add_argument("--horizon-mode", choices=("fixed", "expert"), default="fixed")
        rollout.add_argument("--min-end-ratio", type=float, default=0.5)
        rollout.add_argument("--candidates-per-role", type=int, default=3)
        rollout.add_argument("--scorer-model", default=DEFAULT_MODEL)
        rollout.add_argument("--system-id")
        rollout.add_argument("--temperature", type=float, default=0.8)
        rollout.add_argument("--text-window", type=int, default=30)
        rollout.add_argument("--action-window", type=int, default=5)
        rollout.add_argument("--seed", type=int, default=42)
        rollout.add_argument("--retries", type=int, default=3)
        rollout.add_argument("--limit-lessons", type=int)
        rollout.add_argument("--overwrite", action="store_true")
        rollout.add_argument("--max-length", type=int, default=512)
        rollout.add_argument("--device")
        rollout.add_argument("--local-only", action="store_true")
        rollout.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
        if name == "rollout-bc":
            rollout.add_argument(
                "--checkpoint",
                type=Path,
                default=Path("checkpoints/baselines/sft_bc"),
            )
        rollout.set_defaults(handler=run_rollouts)

    freeze = subparsers.add_parser(
        "freeze-lm-candidates",
        help="generate shared candidate pools for pre-frozen classroom states",
    )
    freeze.add_argument("--state-dir", type=Path, required=True)
    freeze.add_argument("--lesson-dir", type=Path)
    freeze.add_argument("--contract", type=Path)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.add_argument("--api-model", default=DEFAULT_API_MODEL)
    freeze.add_argument("--api-key-env", default="OPENAI_API_KEY")
    freeze.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", DEFAULT_API_BASE_URL),
    )
    freeze.add_argument("--candidates-per-role", type=int, default=3)
    freeze.add_argument("--temperature", type=float, default=0.8)
    freeze.add_argument("--seed", type=int, default=42)
    freeze.add_argument("--retries", type=int, default=3)
    freeze.add_argument("--max-states-per-lesson", type=int)
    freeze.add_argument("--limit-lessons", type=int)
    freeze.add_argument("--overwrite", action="store_true")
    freeze.set_defaults(handler=freeze_lm_candidates)

    frozen = subparsers.add_parser(
        "rerank-lm-frozen",
        help="rerank an immutable shared candidate-pool artifact with a local LM",
    )
    frozen.add_argument("--candidate-pool-dir", type=Path, required=True)
    frozen.add_argument(
        "--output-dir",
        type=Path,
        default=Path("traj_baselines/lm_likelihood_rerank_frozen"),
    )
    frozen.add_argument("--system-id", default="lm_likelihood_rerank_frozen")
    frozen.add_argument("--scorer-model", default=DEFAULT_MODEL)
    frozen.add_argument("--max-length", type=int, default=512)
    frozen.add_argument("--seed", type=int, default=42)
    frozen.add_argument("--device")
    frozen.add_argument("--local-only", action="store_true")
    frozen.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    frozen.add_argument("--limit-lessons", type=int)
    frozen.add_argument("--overwrite", action="store_true")
    frozen.set_defaults(handler=rerank_frozen_lm_candidates)
    return parser


def main() -> None:
    load_env_file()
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
