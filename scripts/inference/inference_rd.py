"""推理（RationaleDualHeadLLM）：对 expert_data 下每个课堂运行 rationale+policy 与角色 LLM，保存轨迹到 traj_rd/。"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
# import time
from pathlib import Path
from typing import Any

import torch
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from tqdm import tqdm

from scripts.inference.prompts import role_system_prompt, symbol_descriptions
from iqlearning.actions import END_INDEX, ROLES, SYMBOLS, action_to_index, index_to_action
from iqlearning.data import (
    RATIONALE_END,
    RATIONALE_START,
    build_rationale_mask,
    format_sft_prompt,
    window_state,
)
from iqlearning.model import (
    RationaleDualHeadLLM,
    load_rationale_checkpoint,
)


ROOT = Path(__file__).resolve().parents[2]


def load_project_dotenv(path: Path) -> None:
    """读取项目 .env；没有 python-dotenv 时使用内置 KEY=VALUE 解析。"""
    try:
        from dotenv import load_dotenv
    except ImportError:
        if not path.is_file():
            return
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            os.environ.setdefault(key, value)
        return
    load_dotenv(path)


load_project_dotenv(ROOT / ".env")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
CHECKPOINT = Path("checkpoints/sft_stage2_4/final")
MAX_LENGTH = 512
MAX_NEW_TOKENS = 256
# 0.6 在保留动作语义稳定性的同时，避免贪心解码反复选择训练集中的最高频句式。
RATIONALE_TEMPERATURE = 0.6
MAX_STEPS = 180
POLICY_TEXT_WINDOW = 2
POLICY_ACTION_WINDOW = 2
ROLE_TEXT_WINDOW = 30
ROLE_ACTION_WINDOW = 5
DEVICE = None
LOCAL_ONLY = False
TRUST_REMOTE_CODE = True

EXPERT_DATA_DIR = Path("artifacts/g1_formal/splits/test/expert_data")
DATA_DIR = Path("artifacts/g1_formal/splits/test/data")
TRAJ_DIR = Path("traj_rd_1")
RESUME_CHECKPOINT_DIR = TRAJ_DIR / ".checkpoints"

RESUME = True
FORCE_RESTART = False
CHECKPOINT_INTERVAL = 1
END_MIN_STEP = 80
END_LOGIT_MARGIN = 3.0

ROLE_API_PROVIDER = "deepseek"
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "").strip()
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip()
STUDENT_MODEL = os.environ.get("DEEPSEEK_STUDENT_MODEL", DEEPSEEK_MODEL).strip()
TEACHER_MODEL = os.environ.get("DEEPSEEK_TEACHER_MODEL", DEEPSEEK_MODEL).strip()
LLM_TEMPERATURE = 0.8
CANDIDATES_PER_ROLE = 3
CANDIDATE_JSON_MAX_RETRIES = 3
API_TRANSIENT_RETRIES = 8
API_REQUEST_TIMEOUT_SECONDS = 120.0
SAVE_POLICY_TOP_K = 5
SYSTEM_ID = "la_iql"
RUN_SEED = 42
POLICY_SCORE_SEMANTICS = "q_value"

# "direct": policy 直接选择动作，再通知对应角色模型生成发言（默认）。
# "candidate_rerank": 两个角色各生成 3 个 action-utterance 候选，再由 policy 重排。
GENERATION_MODE = "direct"
GENERATION_MODES = ("direct", "candidate_rerank")


def inference_config_fingerprint() -> dict[str, Any]:
    return {
        "policy_backend": "rationale_dual_head",
        "checkpoint": str(CHECKPOINT),
        "max_steps": MAX_STEPS,
        "max_length": MAX_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "rationale_temperature": RATIONALE_TEMPERATURE,
        "policy_text_window": POLICY_TEXT_WINDOW,
        "policy_action_window": POLICY_ACTION_WINDOW,
        "role_text_window": ROLE_TEXT_WINDOW,
        "role_action_window": ROLE_ACTION_WINDOW,
        "student_model": STUDENT_MODEL,
        "teacher_model": TEACHER_MODEL,
        "role_api_provider": ROLE_API_PROVIDER,
        "role_api_base_url": DEEPSEEK_BASE_URL,
        "llm_temperature": LLM_TEMPERATURE,
        "candidates_per_role": CANDIDATES_PER_ROLE,
        "generation_mode": GENERATION_MODE,
        "save_policy_top_k": SAVE_POLICY_TOP_K,
        "end_min_step": END_MIN_STEP,
        "end_logit_margin": END_LOGIT_MARGIN,
        "system_id": SYSTEM_ID,
        "seed": RUN_SEED,
        "policy_score_semantics": POLICY_SCORE_SEMANTICS,
    }


def save_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def is_lesson_complete(traj_path: Path) -> bool:
    if not traj_path.is_file():
        return False
    try:
        with traj_path.open(encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False
    return (
        isinstance(data.get("text"), list)
        and isinstance(data.get("actions"), list)
        and isinstance(data.get("rationales"), list)
        and data.get("ended_by") in ("END", "max_steps")
        and data.get("config") == inference_config_fingerprint()
    )


def load_resume_checkpoint(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    required = (
        "full_text",
        "full_actions",
        "full_rationales",
        "full_turn_records",
        "next_step",
        "lesson_meta",
    )
    if not all(key in data for key in required):
        return None
    if data.get("config") != inference_config_fingerprint():
        return None
    return data


def load_rd_model(
    checkpoint_dir: Path,
    device: torch.device,
) -> tuple[RationaleDualHeadLLM, object]:
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(
            f"未找到 RationaleDualHead checkpoint: {checkpoint_dir}\n"
            "请先运行 python -m scripts.training.sft 完成训练，或修改 CHECKPOINT 路径。"
        )
    return load_rationale_checkpoint(
        checkpoint_dir,
        device=device,
        trust_remote_code=TRUST_REMOTE_CODE,
        local_files_only=LOCAL_ONLY,
    )


def apply_end_logit_suppression(logits: torch.Tensor, step: int) -> tuple[torch.Tensor, bool]:
    logits = logits.clone()
    if step >= END_MIN_STEP:
        return logits, False
    cap = logits[:END_INDEX].max() - END_LOGIT_MARGIN
    logits[END_INDEX] = torch.min(logits[END_INDEX], cap)
    return logits, True


def finalize_logits(logits: torch.Tensor, step: int) -> tuple[torch.Tensor, float, float, bool]:
    raw_end = float(logits[END_INDEX].item())
    adjusted_logits, suppressed = apply_end_logit_suppression(logits, step)
    adj_end = float(adjusted_logits[END_INDEX].item())
    return adjusted_logits, raw_end, adj_end, suppressed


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
def generate_rationale(
    model: RationaleDualHeadLLM,
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = RATIONALE_TEMPERATURE,
) -> tuple[str, torch.Tensor, torch.Tensor]:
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
    pad_id = tokenizer.pad_token_id

    start_ids = tokenizer(RATIONALE_START, add_special_tokens=False)["input_ids"]
    prompt_len = input_ids.shape[1]
    input_ids = torch.cat(
        [input_ids, torch.tensor([start_ids], dtype=torch.long, device=device)],
        dim=1,
    )
    attention_mask = torch.cat(
        [
            attention_mask,
            torch.ones((1, len(start_ids)), dtype=attention_mask.dtype, device=device),
        ],
        dim=1,
    )

    stop_ids = list(dict.fromkeys(
        token_id for token_id in (eos_id, end_id, pad_id) if token_id is not None
    ))
    generation_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": stop_ids,
        "pad_token_id": pad_id if pad_id is not None else eos_id,
        "use_cache": True,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        generation_kwargs["temperature"] = temperature
    input_ids = model.causal_lm.generate(**generation_kwargs)
    attention_mask = torch.ones_like(input_ids, dtype=attention_mask.dtype, device=device)

    new_ids = input_ids[0, prompt_len:]
    generated = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
    return generated, input_ids, attention_mask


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


@torch.no_grad()
def score_actions(
    state: dict,
    step: int,
    *,
    model: RationaleDualHeadLLM,
    tokenizer,
    device: torch.device,
    max_new_tokens: int = MAX_NEW_TOKENS,
    rationale_temperature: float = RATIONALE_TEMPERATURE,
) -> tuple[torch.Tensor, float, float, bool, str, bool]:
    prompt = format_sft_prompt(state, tokenizer=tokenizer)
    generated, input_ids, attention_mask = generate_rationale(
        model,
        tokenizer,
        prompt,
        device,
        max_new_tokens=max_new_tokens,
        temperature=rationale_temperature,
    )

    start_id = tokenizer.convert_tokens_to_ids(RATIONALE_START)
    end_id = tokenizer.convert_tokens_to_ids(RATIONALE_END)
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
    logits = outputs.policy_logits.squeeze(0)
    adjusted_logits, raw_end, adj_end, suppressed = finalize_logits(logits, step)
    rationale = extract_rationale(generated)
    rationale_closed = RATIONALE_END in generated
    return adjusted_logits, raw_end, adj_end, suppressed, rationale, rationale_closed


def parse_json_response(raw: str) -> Any:
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    return json.loads(raw)


def create_chat_completion(
    client: OpenAI,
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
):
    """Retry only transient transport/service failures without changing the generation seed."""
    for api_attempt in range(API_TRANSIENT_RETRIES):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                seed=seed,
            )
        except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError):
            if api_attempt + 1 >= API_TRANSIENT_RETRIES:
                raise
            time.sleep(min(30.0, 2.0 ** (api_attempt + 1)))


def candidate_user_prompt(role: str, state: dict, count: int) -> str:
    desc_lines = "\n".join(
        f"- {symbol}: {symbol_descriptions().get(symbol, symbol)}" for symbol in SYMBOLS
    )
    history = state.get("action_history", [])
    return "\n".join(
        [
            f"请作为{role}，基于当前课堂状态生成 {count} 条候选下一步。",
            "",
            "每条候选必须同时包含动作和发言。动作只能从下列符号中选择：",
            desc_lines,
            "",
            "请只输出 JSON 数组，不要输出解释文字。格式：",
            f'[{{"role":"{role}","symbol":"Ipk","utterance":"一句自然课堂发言"}}]',
            "",
            "要求：",
            f"- role 必须固定为 {role}",
            "- symbol 必须是上面列出的英文符号之一",
            "- utterance 不要带角色名前缀，不要为空",
            "- 三条候选的 symbol 必须互不相同，并体现不同的教学推进方式或回应方式",
            "",
            "【最近对话】",
            "\n".join(state.get("text", [])) or "（尚无对话）",
            "",
            "【最近动作】",
            " | ".join(f"{r} {s}" for r, s in history) if history else "无",
        ]
    )


def normalize_candidate(raw: Any, expected_role: str) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    role = str(raw.get("role", expected_role)).strip()
    symbol = str(raw.get("symbol", "")).strip()
    utterance = str(raw.get("utterance", "")).strip()
    if role != expected_role or symbol not in SYMBOLS or not utterance:
        return None
    try:
        action_idx = action_to_index([role, symbol])
    except ValueError:
        return None
    return {
        "role": role,
        "symbol": symbol,
        "utterance": utterance,
        "action_idx": action_idx,
    }


def generate_role_candidates(
    client: OpenAI,
    role: str,
    state: dict,
    meta: dict,
    *,
    model: str,
    temperature: float,
    seed: int,
    count: int = CANDIDATES_PER_ROLE,
) -> list[dict[str, Any]]:
    messages = [
        {"role": "system", "content": role_system_prompt(role, meta)},
        {"role": "user", "content": candidate_user_prompt(role, state, count)},
    ]
    last_error: Exception | None = None
    for attempt in range(1, CANDIDATE_JSON_MAX_RETRIES + 1):
        response = create_chat_completion(
            client,
            model=model,
            messages=messages,
            temperature=temperature,
            seed=seed + attempt - 1,
        )
        content = (response.choices[0].message.content or "").strip()
        try:
            data = parse_json_response(content)
            if not isinstance(data, list):
                raise ValueError("候选结果必须是 JSON 数组")
            candidates = [
                item
                for item in (normalize_candidate(item, role) for item in data)
                if item is not None
            ]
            unique_candidates: list[dict[str, Any]] = []
            seen_symbols: set[str] = set()
            seen_utterances: set[str] = set()
            for candidate in candidates:
                normalized_utterance = re.sub(r"\s+", "", candidate["utterance"])
                if (
                    candidate["symbol"] in seen_symbols
                    or normalized_utterance in seen_utterances
                ):
                    continue
                seen_symbols.add(candidate["symbol"])
                seen_utterances.add(normalized_utterance)
                unique_candidates.append(candidate)
            if len(unique_candidates) >= count:
                return unique_candidates[:count]
            raise ValueError(f"需要 {count} 条 symbol 和 utterance 均不同的合法候选")
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            last_error = exc
            if attempt >= CANDIDATE_JSON_MAX_RETRIES:
                break
            messages = [
                *messages,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": (
                        "上一次输出无法解析为合法候选。请只输出 JSON 数组，"
                        f"每项必须包含 role={role!r}、合法 symbol 和非空 utterance；"
                        f"请给出恰好 {count} 项，且 symbol 与 utterance 均不重复。"
                    ),
                },
            ]
    raise RuntimeError(f"{role} 候选生成失败") from last_error


def rerank_candidates(
    candidates: list[dict[str, Any]],
    logits: torch.Tensor,
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("没有候选可重排序")
    return max(candidates, key=lambda item: float(logits[int(item["action_idx"])].item()))


def candidate_confidences(
    candidates: list[dict[str, Any]],
    logits: torch.Tensor,
) -> list[float]:
    """Return candidate probabilities in the full policy action space."""
    probabilities = torch.softmax(logits.float(), dim=-1)
    return [float(probabilities[int(item["action_idx"])].item()) for item in candidates]


def generate_candidate_batch(
    client: OpenAI,
    state: dict,
    meta: dict,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    def generate_for_role(role_index: int) -> list[dict[str, Any]]:
        role = ROLES[role_index]
        return generate_role_candidates(
            client,
            role,
            state,
            meta,
            model=STUDENT_MODEL if role_index == 0 else TEACHER_MODEL,
            temperature=LLM_TEMPERATURE,
            seed=seed + role_index * 1000,
        )

    # 两个角色只读取同一冻结状态，使用不同 seed；并行不会改变候选定义或重排结果。
    with ThreadPoolExecutor(max_workers=2) as executor:
        student_future = executor.submit(generate_for_role, 0)
        teacher_future = executor.submit(generate_for_role, 1)
        return [*student_future.result(), *teacher_future.result()]


def policy_distribution_record(logits: torch.Tensor) -> tuple[list[float], list[dict[str, Any]]]:
    """Serialize the frozen 31-way policy distribution for G2/G3 auditing."""
    probabilities = torch.softmax(logits.float(), dim=-1)
    top_k = min(SAVE_POLICY_TOP_K, probabilities.numel())
    values, indices = torch.topk(probabilities, k=top_k)
    top_actions = []
    for probability, index in zip(values.tolist(), indices.tolist()):
        top_actions.append(
            {
                "action_idx": int(index),
                "action": index_to_action(int(index)),
                "probability": float(probability),
            }
        )
    return [float(value) for value in probabilities.tolist()], top_actions


def realization_user_prompt(
    role: str,
    symbol: str,
    state: dict,
    rationale: str,
) -> str:
    """Ask the role LLM to realize, rather than re-decide, the policy action."""
    desc = symbol_descriptions().get(symbol, symbol)
    history = state.get("action_history", [])
    return "\n".join(
        [
            "请只实现已经确定的下一步课堂动作，不要改选其他动作。",
            f"固定角色：{role}",
            f"固定动作：{symbol}（{desc}）",
            "",
            "输出必须是一个 JSON 对象，格式：",
            '{"utterance":"一句自然、具体的课堂发言"}',
            "",
            "质量要求：",
            "- 发言必须清楚实现固定动作，并与角色、课题及最近上下文一致",
            "- 自然推进知识交流；优先回应上一轮尚未解决的问题或引出合理下一步",
            "- 不输出动作符号、角色前缀、分析、解释或 JSON 以外的文字",
            "- 不照抄最近发言，不重复已经回答的问题，不虚构上下文没有依据的事实",
            "- 教师发言应可执行且有教学目的；学生发言应符合学生身份和当前认知进程",
            "",
            "策略模型的决策依据（仅供保持语义一致，不要复述）：",
            rationale or "根据当前课堂状态选择该动作。",
            "",
            "最近对话：",
            "\n".join(state.get("text", [])) or "（尚无对话）",
            "",
            "最近动作：",
            " | ".join(f"{r} {s}" for r, s in history) if history else "无",
        ]
    )


def generate_action_realization(
    client: OpenAI,
    role: str,
    symbol: str,
    state: dict,
    meta: dict,
    rationale: str,
    *,
    seed: int,
) -> str:
    """Generate one utterance constrained to the policy-selected action."""
    messages = [
        {"role": "system", "content": role_system_prompt(role, meta)},
        {
            "role": "user",
            "content": realization_user_prompt(role, symbol, state, rationale),
        },
    ]
    last_error: Exception | None = None
    for attempt in range(1, CANDIDATE_JSON_MAX_RETRIES + 1):
        response = create_chat_completion(
            client,
            model=STUDENT_MODEL if role == ROLES[0] else TEACHER_MODEL,
            messages=messages,
            temperature=LLM_TEMPERATURE,
            seed=seed + attempt - 1,
        )
        content = (response.choices[0].message.content or "").strip()
        try:
            data = parse_json_response(content)
            if not isinstance(data, dict):
                raise ValueError("结果必须是 JSON 对象")
            utterance = str(data.get("utterance", "")).strip()
            if not utterance:
                raise ValueError("utterance 不能为空")
            return utterance
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            last_error = exc
            if attempt < CANDIDATE_JSON_MAX_RETRIES:
                messages.extend(
                    [
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": '格式不合法。只输出 {"utterance":"..."}，不要添加其他字段或文字。',
                        },
                    ]
                )
    raise RuntimeError(f"{role} {symbol} 的动作实现生成失败") from last_error


def policy_state(full_text: list, full_actions: list) -> dict:
    return window_state(
        {"text": full_text, "action_history": full_actions},
        text_window=POLICY_TEXT_WINDOW,
        action_window=POLICY_ACTION_WINDOW,
    )


def role_state(full_text: list, full_actions: list) -> dict:
    return window_state(
        {"text": full_text, "action_history": full_actions},
        text_window=ROLE_TEXT_WINDOW,
        action_window=ROLE_ACTION_WINDOW,
    )


def create_role_client() -> OpenAI:
    client_kwargs: dict = {
        "timeout": API_REQUEST_TIMEOUT_SECONDS,
        "max_retries": 0,
        "api_key": DEEPSEEK_API_KEY,
    }
    if DEEPSEEK_BASE_URL:
        client_kwargs["base_url"] = DEEPSEEK_BASE_URL
    return OpenAI(**client_kwargs)


def run_inference(
    client: OpenAI,
    initial_state: dict,
    lesson_meta: dict,
    *,
    lesson_id: int | None,
    expert_file: str,
    resume_ckpt_path: Path,
    model: RationaleDualHeadLLM,
    tokenizer,
    device: torch.device,
    resume_data: dict | None = None,
    step_pbar: tqdm | None = None,
) -> dict:
    if resume_data is not None:
        full_text = list(resume_data["full_text"])
        full_actions = [list(item) for item in resume_data["full_actions"]]
        full_rationales = list(resume_data["full_rationales"])
        full_turn_records = list(resume_data["full_turn_records"])
        start_step = int(resume_data["next_step"])
    else:
        full_text = list(initial_state.get("text", []))
        full_actions = [list(item) for item in initial_state.get("action_history", [])]
        full_rationales = []
        full_turn_records = []
        start_step = 1

    if step_pbar is not None:
        step_pbar.reset(total=MAX_STEPS)
        step_pbar.n = start_step - 1
        step_pbar.refresh()

    for step in range(start_step, MAX_STEPS + 1):
        api_seed = RUN_SEED * 10_000_000 + (int(lesson_id or 0) % 10_000) * 1000 + step
        logits, raw_end, adj_end, end_suppressed, rationale, rationale_closed = score_actions(
            policy_state(full_text, full_actions),
            step,
            model=model,
            tokenizer=tokenizer,
            device=device,
        )
        full_rationales.append(rationale)
        probabilities, top_actions = policy_distribution_record(logits)
        policy_argmax_idx = int(torch.argmax(logits).item())
        state_snapshot = role_state(full_text, full_actions)

        if policy_argmax_idx == END_INDEX:
            full_actions.append(["END"])
            full_turn_records.append(
                {
                    "turn_id": step,
                    "state": state_snapshot,
                    "rationale": rationale,
                    "rationale_closed": rationale_closed,
                    "selected_action": ["END"],
                    "selected_action_idx": END_INDEX,
                    "selected_action_probability": probabilities[END_INDEX],
                    "policy_probabilities": probabilities,
                    "policy_top_actions": top_actions,
                    "generation_mode": GENERATION_MODE,
                    "selected_utterance": None,
                }
            )
            if step_pbar is not None:
                step_pbar.set_postfix(ended="END", text=len(full_text), act=len(full_actions))
                step_pbar.update(MAX_STEPS - step_pbar.n)
            resume_ckpt_path.unlink(missing_ok=True)
            return {
                "system_id": SYSTEM_ID,
                "model_seed": RUN_SEED,
                "generation_seed": RUN_SEED,
                "meta": lesson_meta,
                "text": full_text,
                "actions": full_actions,
                "rationales": full_rationales,
                "turn_records": full_turn_records,
                "ended_by": "END",
                "steps": step,
                "config": inference_config_fingerprint(),
            }

        if GENERATION_MODE == "direct":
            selected_idx = policy_argmax_idx
            role, symbol = index_to_action(selected_idx)
            utterance = generate_action_realization(
                client,
                role,
                symbol,
                state_snapshot,
                lesson_meta,
                rationale,
                seed=api_seed,
            )
            candidates = [
                {
                    "role": role,
                    "symbol": symbol,
                    "utterance": utterance,
                    "action_idx": selected_idx,
                }
            ]
            candidate_probabilities = [probabilities[selected_idx]]
        elif GENERATION_MODE == "candidate_rerank":
            candidates = generate_candidate_batch(
                client,
                state_snapshot,
                lesson_meta,
                seed=api_seed,
            )
            candidate_probabilities = candidate_confidences(candidates, logits)
            selected = rerank_candidates(candidates, logits)
            selected_idx = int(selected["action_idx"])
            role = str(selected["role"])
            symbol = str(selected["symbol"])
            utterance = str(selected["utterance"])
        else:
            raise ValueError(
                f"未知 GENERATION_MODE={GENERATION_MODE!r}；"
                f"可选值为 {GENERATION_MODES}"
            )
        full_text.append(f"{role}：{utterance}")
        full_actions.append([role, symbol])
        full_turn_records.append(
            {
                "turn_id": step,
                "state": state_snapshot,
                "rationale": rationale,
                "rationale_closed": rationale_closed,
                "role": role,
                "selected_action": [role, symbol],
                "selected_action_idx": selected_idx,
                "selected_action_probability": probabilities[selected_idx],
                "policy_probabilities": probabilities,
                "policy_top_actions": top_actions,
                "generation_mode": GENERATION_MODE,
                "policy_argmax_action": index_to_action(policy_argmax_idx),
                "policy_argmax_action_idx": policy_argmax_idx,
                "all_candidate_actions": [
                    [candidate["role"], candidate["symbol"]] for candidate in candidates
                ],
                "all_candidate_utterances": [
                    candidate["utterance"] for candidate in candidates
                ],
                "candidate_action_indices": [
                    int(candidate["action_idx"]) for candidate in candidates
                ],
                "candidate_action_probabilities": candidate_probabilities,
                "selected_utterance": utterance,
            }
        )

        if step_pbar is not None:
            step_pbar.update(1)
            step_pbar.set_postfix(
                role=role,
                symbol=symbol,
                text=len(full_text),
                act=len(full_actions),
                p=f"{probabilities[selected_idx]:.3f}",
                end=f"{raw_end:.1f}->{adj_end:.1f}" if end_suppressed else f"{adj_end:.1f}",
            )

        if step % CHECKPOINT_INTERVAL == 0:
            save_json_atomic(
                resume_ckpt_path,
                {
                    "lesson_id": lesson_id,
                    "lesson_meta": lesson_meta,
                    "initial_state": initial_state,
                    "expert_file": expert_file,
                    "full_text": full_text,
                    "full_actions": full_actions,
                    "full_rationales": full_rationales,
                    "full_turn_records": full_turn_records,
                    "next_step": step + 1,
                    "config": inference_config_fingerprint(),
                },
            )

    if step_pbar is not None:
        step_pbar.set_postfix(ended="max", text=len(full_text), act=len(full_actions))
        if step_pbar.n < MAX_STEPS:
            step_pbar.update(MAX_STEPS - step_pbar.n)
    resume_ckpt_path.unlink(missing_ok=True)
    return {
        "system_id": SYSTEM_ID,
        "model_seed": RUN_SEED,
        "generation_seed": RUN_SEED,
        "meta": lesson_meta,
        "text": full_text,
        "actions": full_actions,
        "rationales": full_rationales,
        "turn_records": full_turn_records,
        "ended_by": "max_steps",
        "steps": MAX_STEPS,
        "config": inference_config_fingerprint(),
    }


def run_one_lesson(
    expert_path: Path,
    data_path: Path,
    *,
    client: OpenAI,
    model: RationaleDualHeadLLM,
    tokenizer,
    device: torch.device,
) -> tuple[str, dict | None, str | None]:
    out_path = TRAJ_DIR / expert_path.name
    resume_path = RESUME_CHECKPOINT_DIR / expert_path.name
    lesson_name = expert_path.stem

    if RESUME and not FORCE_RESTART and is_lesson_complete(out_path):
        return "skipped", None, lesson_name

    with expert_path.open(encoding="utf-8") as f:
        lesson = json.load(f)

    lesson_id = lesson.get("id")
    lesson_meta = {k: lesson.get(k, "") for k in ("name", "subject", "stage", "grade")}

    with data_path.open(encoding="utf-8") as f:
        samples = json.load(f)
    if not samples:
        raise ValueError(f"{data_path} 为空列表")
    initial_state = samples[0].get("state")
    if not initial_state or "text" not in initial_state:
        raise ValueError(f"{data_path} 首条样本缺少 state.text")

    resume_data = None
    if RESUME and not FORCE_RESTART:
        resume_data = load_resume_checkpoint(resume_path)
        if resume_data is not None:
            tqdm.write(f"续跑 {expert_path.name}：从步骤 {resume_data['next_step']} 继续")

    step_pbar = tqdm(
        total=MAX_STEPS,
        desc=f"  {lesson_name[:28]}",
        unit="步",
        leave=False,
        dynamic_ncols=True,
    )
    try:
        traj = run_inference(
            client,
            initial_state,
            lesson_meta,
            lesson_id=lesson_id,
            expert_file=expert_path.name,
            resume_ckpt_path=resume_path,
            model=model,
            tokenizer=tokenizer,
            device=device,
            resume_data=resume_data,
            step_pbar=step_pbar,
        )
    finally:
        step_pbar.close()

    traj["lesson_id"] = lesson_id
    save_json_atomic(out_path, traj)
    return "completed", traj, lesson_name


def main() -> None:
    if GENERATION_MODE not in GENERATION_MODES:
        raise ValueError(
            f"未知 GENERATION_MODE={GENERATION_MODE!r}；可选值为 {GENERATION_MODES}"
        )
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("请在项目 .env 中设置 DEEPSEEK_API_KEY")
    if not DEEPSEEK_BASE_URL:
        raise RuntimeError("请在项目 .env 中设置 DEEPSEEK_BASE_URL")

    device = torch.device(DEVICE or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(RUN_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RUN_SEED)
    model, tokenizer = load_rd_model(CHECKPOINT, device)

    lessons = [
        (expert_path, DATA_DIR / expert_path.name)
        for expert_path in sorted(EXPERT_DATA_DIR.glob("*.json"))
    ]
    for _, data_path in lessons:
        if not data_path.is_file():
            raise FileNotFoundError(f"未找到对应 data 文件: {data_path}")

    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    RESUME_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    done = resumed = pending = 0
    for expert_path, _ in lessons:
        traj_path = TRAJ_DIR / expert_path.name
        resume_path = RESUME_CHECKPOINT_DIR / expert_path.name
        if RESUME and not FORCE_RESTART and is_lesson_complete(traj_path):
            done += 1
        elif RESUME and not FORCE_RESTART and load_resume_checkpoint(resume_path):
            resumed += 1
        else:
            pending += 1

    skipped = done if RESUME and not FORCE_RESTART else 0
    tqdm.write(f"策略: RationaleDualHeadLLM @ {CHECKPOINT}")
    tqdm.write(f"设备: {device}")
    tqdm.write(
        f"Rationale 生成: max_new_tokens={MAX_NEW_TOKENS} temperature={RATIONALE_TEMPERATURE}"
    )
    tqdm.write(
        f"角色 API: {ROLE_API_PROVIDER} | 学生模型: {STUDENT_MODEL} | 老师模型: {TEACHER_MODEL}"
    )
    tqdm.write(f"生成方式: {GENERATION_MODE}")
    tqdm.write(
        f"策略窗口: text={POLICY_TEXT_WINDOW} action={POLICY_ACTION_WINDOW} | "
        f"角色窗口: text={ROLE_TEXT_WINDOW} action={ROLE_ACTION_WINDOW}"
    )
    tqdm.write(
        f"课堂数: {len(lessons)} | 已完成: {done} | "
        f"步级断点: {resumed} | 待运行: {pending}"
    )
    tqdm.write(f"断点重启: {'开' if RESUME else '关'} | 强制重跑: {'是' if FORCE_RESTART else '否'}")
    tqdm.write(f"END 抑制: 步数 < {END_MIN_STEP} 时压至非 END 最大 logit - {END_LOGIT_MARGIN}")
    tqdm.write(f"输出目录: {TRAJ_DIR}")
    tqdm.write("=" * 60)

    completed_this_run = 0
    client = create_role_client()
    lesson_pbar = tqdm(lessons, desc="课堂", unit="课", dynamic_ncols=True)
    for expert_path, data_path in lesson_pbar:
        lesson_pbar.set_postfix_str(expert_path.stem)
        status, traj, lesson_name = run_one_lesson(
            expert_path,
            data_path,
            client=client,
            model=model,
            tokenizer=tokenizer,
            device=device,
        )
        if status == "skipped":
            lesson_pbar.set_postfix_str(f"跳过 {lesson_name}")
            continue
        completed_this_run += 1
        lesson_pbar.set_postfix(
            ended=traj["ended_by"],
            text=len(traj["text"]),
            act=len(traj["actions"]),
        )
        tqdm.write(
            f"完成 {expert_path.name} | {traj['ended_by']} | "
            f"对话 {len(traj['text'])} 句 | action {len(traj['actions'])} 条 | "
            f"rationale {len(traj['rationales'])} 条"
        )
    lesson_pbar.close()

    tqdm.write("=" * 60)
    tqdm.write(
        f"本次新完成 {completed_this_run} 个课堂 | "
        f"累计完成 {skipped + completed_this_run}/{len(lessons)} | "
        f"轨迹目录 {TRAJ_DIR}"
    )


if __name__ == "__main__":
    main()
