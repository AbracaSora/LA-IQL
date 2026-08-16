"""在固定验证状态上比较 Stage 3 与 Stage 4 的 Rationale 闭合质量。"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import torch

from iqlearning.data import RATIONALE_END, RATIONALE_START, format_sft_prompt
from iqlearning.model import load_rationale_checkpoint


BEFORE_CHECKPOINT = Path("checkpoints/sft_stage3_3/final")
AFTER_CHECKPOINT = Path("checkpoints/sft_stage4_closure/final")
VALIDATION_DIR = Path("artifacts/g1_formal/splits/validation/data")
OUTPUT_JSON = Path("artifacts/g1_formal_100/rationale_closure_validation.json")
OUTPUT_MD = Path("artifacts/g1_formal_100/rationale_closure_validation.md")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_STATES = 50
MAX_NEW_TOKENS = 192

CONTROL_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")
SUSPICIOUS_FRAGMENTS = ("atuur", "стоимо")


def load_fixed_states() -> list[dict]:
    states: list[dict] = []
    for path in sorted(VALIDATION_DIR.glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        for record in records:
            state = record.get("state")
            if state:
                states.append(state)
            if len(states) >= MAX_STATES:
                return states
    if not states:
        raise RuntimeError(f"没有在 {VALIDATION_DIR} 找到验证状态")
    return states


@torch.inference_mode()
def generate_one(model, tokenizer, state: dict) -> dict:
    prompt = format_sft_prompt(state, tokenizer=tokenizer)
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=512,
    )
    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)
    start_ids = tokenizer(
        RATIONALE_START,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].to(DEVICE)
    prompt_len = input_ids.shape[1]
    input_ids = torch.cat((input_ids, start_ids), dim=1)
    attention_mask = torch.cat((attention_mask, torch.ones_like(start_ids)), dim=1)

    end_id = tokenizer.convert_tokens_to_ids(RATIONALE_END)
    stop_ids = list(dict.fromkeys(
        token_id
        for token_id in (end_id, tokenizer.eos_token_id, tokenizer.pad_token_id)
        if token_id is not None
    ))
    generated = model.causal_lm.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
        eos_token_id=stop_ids,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    new_ids = generated[0, prompt_len:]
    text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
    closed = RATIONALE_END in text
    body = text.split(RATIONALE_END, 1)[0].removeprefix(RATIONALE_START).strip()
    repeated = bool(re.search(r"(.{8,}?)\1{2,}", body, flags=re.DOTALL))
    return {
        "text": text,
        "closed": closed,
        "token_count": int(new_ids.numel()),
        "control_marker_leak": any(marker in body for marker in CONTROL_MARKERS),
        "suspicious_fragment": any(fragment in body for fragment in SUSPICIOUS_FRAGMENTS),
        "repeated_fragment": repeated,
    }


def evaluate(checkpoint: Path, states: list[dict]) -> dict:
    model, tokenizer = load_rationale_checkpoint(
        checkpoint,
        device=DEVICE,
        trust_remote_code=True,
        local_files_only=False,
    )
    model.eval()
    samples = [generate_one(model, tokenizer, state) for state in states]
    count = len(samples)
    result = {
        "checkpoint": str(checkpoint),
        "sample_count": count,
        "closure_count": sum(item["closed"] for item in samples),
        "closure_rate": sum(item["closed"] for item in samples) / count,
        "control_marker_leak_count": sum(item["control_marker_leak"] for item in samples),
        "suspicious_fragment_count": sum(item["suspicious_fragment"] for item in samples),
        "repeated_fragment_count": sum(item["repeated_fragment"] for item in samples),
        "mean_generated_tokens": sum(item["token_count"] for item in samples) / count,
        "samples": samples,
    }
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    states = load_fixed_states()
    before = evaluate(BEFORE_CHECKPOINT, states)
    after = evaluate(AFTER_CHECKPOINT, states)
    payload = {"before": before, "after": after}
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    delta = after["closure_rate"] - before["closure_rate"]
    lines = [
        "# Rationale 闭合改进验证",
        "",
        f"固定验证状态数：{len(states)}；生成方式：贪心解码；最大新 token 数：{MAX_NEW_TOKENS}。",
        "",
        "| 检查点 | 闭合数 | 闭合率 | 控制标记泄漏 | 可疑乱码片段 | 重复退化 | 平均生成 token |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in (("Stage 3", before), ("Stage 4", after)):
        lines.append(
            f"| {name} | {result['closure_count']}/{result['sample_count']} | "
            f"{result['closure_rate']:.2%} | {result['control_marker_leak_count']} | "
            f"{result['suspicious_fragment_count']} | {result['repeated_fragment_count']} | "
            f"{result['mean_generated_tokens']:.1f} |"
        )
    lines.extend(("", f"闭合率变化：{delta:+.2%}。", ""))
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
