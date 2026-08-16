"""推理用 prompt 模板加载与拼装。"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from iqlearning.actions import END_INDEX, ROLES, SYMBOLS, SYMBOL_NAMES, action_to_index
from iqlearning.data import format_state

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "prompts" / "inference"

META_FIELD_LABELS = {
    "name": "课题",
    "subject": "学科",
    "stage": "学段",
    "grade": "年级",
}


@lru_cache
def _load(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


@lru_cache
def symbol_descriptions() -> dict[str, str]:
    path = PROMPTS_DIR / "symbols.json"
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return {symbol: SYMBOL_NAMES[symbol] for symbol in SYMBOLS}


@lru_cache
def action_index_legend() -> str:
    desc_map = symbol_descriptions()
    lines = []
    for role in ROLES:
        for symbol in SYMBOLS:
            idx = action_to_index([role, symbol])
            desc = desc_map.get(symbol, symbol)
            lines.append(f"{idx}: {role} {symbol}（{desc}）")
    lines.append(f"{END_INDEX}: END（结束课堂）")
    return "\n".join(lines)


def format_lesson_meta(meta: dict) -> str:
    lines = [
        f"- {label}：{meta[key]}"
        for key, label in META_FIELD_LABELS.items()
        if meta.get(key) not in (None, "")
    ]
    return "\n".join(lines) if lines else "（未提供）"


def policy_system_prompt() -> str:
    desc_text = "\n".join(
        f"- {symbol}：{desc}" for symbol, desc in symbol_descriptions().items()
    )
    return _load("policy_system.txt").format(
        symbol_descriptions=desc_text,
        action_index_legend=action_index_legend(),
    )


def policy_user_prompt(state: dict, meta: dict, *, step: int, max_steps: int) -> str:
    return _load("policy_user.txt").format(
        meta=format_lesson_meta(meta),
        step=step,
        max_steps=max_steps,
        state=format_state(state),
    )


def role_system_prompt(role: str, meta: dict) -> str:
    name = "student_system.txt" if role == "学生" else "teacher_system.txt"
    path = PROMPTS_DIR / name
    if path.is_file():
        base_prompt = _load(name)
    elif role == "学生":
        base_prompt = (
            "你扮演当前课堂中的学生。发言应符合学生的认知进程，"
            "回应最近上下文，并通过提问、解释、质疑、总结或迁移促进真实知识交换。"
            "不要冒充教师，不要虚构课堂中没有依据的事实，也不要重复已经完成的发言。"
        )
    else:
        base_prompt = (
            "你扮演当前课堂中的教师。发言应具有明确、可执行的教学目的，"
            "回应学生最近的理解状态，并通过追问、解释、反馈、总结或指导推进知识建构。"
            "不要冒充学生，不要虚构课堂中没有依据的事实，也不要重复已经完成的发言。"
        )
    return f"{base_prompt}\n\n当前课堂信息：\n{format_lesson_meta(meta)}"


def role_user_prompt(role: str, symbol: str, state: dict, meta: dict) -> str:
    desc = symbol_descriptions().get(symbol, symbol)
    history = state.get("action_history", [])
    return _load("role_user.txt").format(
        meta=format_lesson_meta(meta),
        dialogue="\n".join(state.get("text", [])) or "（尚无对话）",
        history=" | ".join(f"{r} {s}" for r, s in history) if history else "无",
        role=role,
        desc=desc,
        symbol=symbol,
    )


def policy_json_retry_hint() -> str:
    return _load("policy_json_retry.txt")
