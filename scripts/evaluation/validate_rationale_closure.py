"""验证 stage4 是否学会闭合 Rationale；所有参数均硬编码。"""

from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import torch

from scripts.inference.inference_rd import load_rd_model
from iqlearning.data import (
    ACTION_END,
    ACTION_START,
    RATIONALE_END,
    RATIONALE_START,
    format_sft_prompt,
    load_sft_samples,
    parse_sft_completion,
)


CHECKPOINT = Path("checkpoints/sft_stage4_closure/final")
VALIDATION_DATA_DIR = Path("artifacts/g1_formal/splits/validation/data")
OUTPUT_JSON = Path("artifacts/rationale_closure_validation.json")
OUTPUT_MD = Path("artifacts/rationale_closure_validation.md")
SAMPLE_COUNT = 50
SEED = 42
MAX_NEW_TOKENS = 128
CLOSURE_RATE_THRESHOLD = 0.95
CORRUPTION_RATE_THRESHOLD = 0.05

CONTROL_MARKERS = ("<|im_end|>", "<|endoftext|>", "<unk>")
GARBAGE_FRAGMENTS = ("atuur", "ludder", "postavim", "ochallenge")
FOREIGN_SCRIPTS = ("ARABIC", "CYRILLIC", "DEVANAGARI", "GREEK", "HEBREW", "THAI")


def corruption_reasons(text: str) -> list[str]:
    reasons: list[str] = []
    content = text.split(RATIONALE_END, 1)[0]
    if any(marker in content for marker in CONTROL_MARKERS):
        reasons.append("闭合前出现控制符")
    if any(fragment in content for fragment in GARBAGE_FRAGMENTS):
        reasons.append("出现已知乱码片段")
    if any(
        any(script in unicodedata.name(ch, "") for script in FOREIGN_SCRIPTS)
        for ch in content
    ):
        reasons.append("出现异常外文脚本")
    if re.search(r"(.{2,12})\1{4,}", content):
        reasons.append("重复退化")
    return reasons


@torch.inference_mode()
def generate_full_completion(model, tokenizer, state: dict, device: torch.device) -> str:
    prompt = format_sft_prompt(state, tokenizer=tokenizer)
    encoded = tokenizer(
        prompt + RATIONALE_START,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=512,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    prompt_length = input_ids.size(1)
    action_end_id = tokenizer.convert_tokens_to_ids(ACTION_END)
    stop_ids = list(dict.fromkeys(
        token_id
        for token_id in (action_end_id, tokenizer.eos_token_id, tokenizer.pad_token_id)
        if token_id is not None
    ))
    generated = model.causal_lm.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
        eos_token_id=stop_ids,
        pad_token_id=(tokenizer.pad_token_id or tokenizer.eos_token_id),
    )
    suffix = tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=False)
    return (RATIONALE_START + suffix).strip()


def parse_structure(text: str) -> tuple[bool, str | None]:
    parsed = parse_sft_completion(text)
    if parsed is None:
        return False, None
    _, action = parsed
    action_text = "END" if action == ["END"] else ":".join(action)
    return True, action_text


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("该验证脚本应在算力服务器运行，未检测到 CUDA。")
    if not CHECKPOINT.is_dir():
        raise FileNotFoundError(f"未找到训练结果：{CHECKPOINT}")

    samples = load_sft_samples(VALIDATION_DATA_DIR)
    if not samples:
        raise RuntimeError(f"验证集为空：{VALIDATION_DATA_DIR}")
    rng = random.Random(SEED)
    selected = rng.sample(samples, min(SAMPLE_COUNT, len(samples)))

    device = torch.device("cuda")
    model, tokenizer = load_rd_model(CHECKPOINT, device)
    model.eval()

    results: list[dict] = []
    for index, sample in enumerate(selected):
        raw = generate_full_completion(model, tokenizer, sample["state"], device)
        structured, action_text = parse_structure(raw)
        closed = structured
        reasons = corruption_reasons(raw)
        results.append(
            {
                "index": index,
                "closed": closed,
                "valid_full_structure": structured,
                "action_text": action_text,
                "corrupted": bool(reasons),
                "reasons": reasons,
                "output": raw,
            }
        )

    total = len(results)
    closure_rate = sum(item["closed"] for item in results) / total
    corruption_rate = sum(item["corrupted"] for item in results) / total
    passed = (
        closure_rate >= CLOSURE_RATE_THRESHOLD
        and corruption_rate <= CORRUPTION_RATE_THRESHOLD
    )
    report = {
        "checkpoint": str(CHECKPOINT),
        "validation_data": str(VALIDATION_DATA_DIR),
        "sample_count": total,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "full_structure_rate": closure_rate,
        "corruption_rate": corruption_rate,
        "thresholds": {
            "closure_rate_min": CLOSURE_RATE_THRESHOLD,
            "corruption_rate_max": CORRUPTION_RATE_THRESHOLD,
        },
        "passed": passed,
        "samples": results,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    failed_examples = [item for item in results if not item["closed"] or item["corrupted"]][:10]
    lines = [
        "# Rationale 闭合快速验证",
        "",
        f"- 样本数：{total}",
        f"- 完整结构合法率：{closure_rate:.2%}",
        f"- 乱码率：{corruption_rate:.2%}",
        f"- 验收结果：{'通过' if passed else '未通过'}",
        "",
        "## 未通过样例",
        "",
    ]
    if not failed_examples:
        lines.append("无。")
    for item in failed_examples:
        output = item["output"][:500].replace("\n", " ")
        lines.extend([
            f"- 样本 {item['index']}：closed={item['closed']}，原因={item['reasons']}",
            f"  - `{output}`",
        ])
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"完整结构合法率={closure_rate:.2%}，乱码率={corruption_rate:.2%}，验收={'通过' if passed else '未通过'}")
    print(f"详细结果：{OUTPUT_JSON}；中文报告：{OUTPUT_MD}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
