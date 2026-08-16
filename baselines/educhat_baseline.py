"""基于官方 EduChat Hugging Face 推理方式适配 31 类课堂动作 rollout。

无命令行参数；正式参数全部集中在下方常量区。首次运行会下载模型。
"""

from __future__ import annotations

import json
import hashlib
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
import os
os.environ["HF_ENDPOINT"] = "https://huggingface.co"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.g1_baselines import constrained_teacher_system_prompt, load_lesson, parse_json_object
from iqlearning.actions import END_INDEX, ROLES, SYMBOLS, action_to_index
from iqlearning.data import format_state, window_state

# -------------------- 正式实验常量 --------------------
MODEL_ID = "ecnu-icalk/educhat-sft-002-1.8b-qwen1.5"
TOKENIZER_ID = "Qwen/Qwen1.5-1.8B-Chat"
EXPERT_DIR = ROOT / "artifacts" / "g1_formal" / "splits" / "test" / "expert_data"
DATA_DIR = ROOT / "artifacts" / "g1_formal" / "splits" / "test" / "data"
OUTPUT_ROOT = ROOT / "traj_baselines" / "formal_100" / "educhat_1_8b"
SEEDS = (42, 43, 44)
HORIZON_MODE = "fixed"
FIXED_MAX_STEPS = 100
MIN_END_RATIO = 0.5
TEXT_WINDOW = 30
ACTION_WINDOW = 5
MAX_INPUT_TOKENS = 3072
MAX_NEW_TOKENS = 192
TEMPERATURE = 0.8
TOP_P = 0.8
REPETITION_PENALTY = 1.02
DTYPE = torch.bfloat16
OVERWRITE = False
JSON_RETRIES = 3


@dataclass(frozen=True)
class Config:
    model: str
    seed: int
    horizon_mode: str
    max_steps: int
    min_end_step: int
    temperature: float
    top_p: float
    text_window: int
    action_window: int


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def generate_json(model: Any, tokenizer: Any, system: str, user: str, seed: int) -> dict[str, Any]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    ).to(model.device)
    generator = torch.Generator(device=model.device).manual_seed(seed)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            generator=generator,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return parse_json_object(text)


def generate_json_with_retries(model: Any, tokenizer: Any, system: str, user: str, seed: int) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(JSON_RETRIES):
        try:
            return generate_json(model, tokenizer, system, user, seed + attempt)
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            user += "\n上次格式不合法。只输出一个JSON对象，不要Markdown或解释。"
    raise RuntimeError("EduChat 连续返回非法 JSON") from last_error


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("EduChat baseline 默认需要 CUDA；CPU 推理耗时过长。")
    # The EduChat repository omits merges.txt. Its config identifies this
    # vocabulary-compatible Qwen1.5 base tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        device_map="cuda",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).eval()

    pairs = [(path, DATA_DIR / path.name) for path in sorted(EXPERT_DIR.glob("*.json"))]
    for seed in SEEDS:
        random.seed(seed)
        torch.manual_seed(seed)
        for expert_path, data_path in tqdm(pairs, desc=f"EduChat seed={seed}"):
            info, initial = load_lesson(expert_path, data_path)
            output_path = OUTPUT_ROOT / f"seed{seed}" / expert_path.name
            if output_path.is_file() and not OVERWRITE:
                continue
            max_steps = info["expert_steps"] if HORIZON_MODE == "expert" else FIXED_MAX_STEPS
            min_end_step = max(1, round(max_steps * MIN_END_RATIO))
            config = Config(MODEL_ID, seed, HORIZON_MODE, max_steps, min_end_step, TEMPERATURE, TOP_P, TEXT_WINDOW, ACTION_WINDOW)
            full_text = list(initial.get("text", []))
            full_actions = [list(action) for action in initial.get("action_history", [])]
            records = []
            for step in range(1, max_steps + 1):
                state = window_state({"text": full_text, "action_history": full_actions}, text_window=TEXT_WINDOW, action_window=ACTION_WINDOW)
                end_rule = "允许结束" if step >= min_end_step else "禁止结束"
                user = f"当前步：{step}/{max_steps}（{end_rule}）\n当前状态：\n{format_state(state)}\n只输出下一动作和话语的 JSON。"
                value = generate_json_with_retries(model, tokenizer, constrained_teacher_system_prompt(info["meta"]), user, seed * 100000 + step)
                if value.get("end") is True and step >= min_end_step:
                    action, utterance = ["END"], None
                else:
                    role, symbol = str(value.get("role", "")).strip(), str(value.get("symbol", "")).strip()
                    utterance = str(value.get("utterance", "")).strip()
                    if role not in ROLES or symbol not in SYMBOLS or not utterance:
                        raise ValueError(f"EduChat 返回非法动作：{value}")
                    action = [role, symbol]
                records.append({"turn_id": step, "state": state, "selected_action": action, "selected_action_idx": action_to_index(action), "selected_utterance": utterance})
                full_actions.append(action)
                if action_to_index(action) == END_INDEX:
                    break
                full_text.append(f"{action[0]}：{utterance}")
            serialized_config = asdict(config)
            config_hash = hashlib.sha256(
                json.dumps(serialized_config, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            save(output_path, {**info, "system_id": "educhat_1_8b", "model_seed": seed, "generation_seed": seed, "text": full_text, "actions": full_actions, "turn_records": records, "ended_by": "END" if records[-1]["selected_action"] == ["END"] else "max_steps", "steps": len(records), "config": serialized_config, "config_hash": config_hash})


if __name__ == "__main__":
    main()
