"""分析 seed 42 LA-IQL 轨迹中的 rationale 退化；无命令行参数。"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path


TRAJ_DIR = Path("traj_rd/formal_100/la_iql/seed42")
CHECKPOINT_DIR = TRAJ_DIR / ".checkpoints"
OUTPUT = Path("artifacts/g1_formal_100/laiql_rationale_corruption.md")

CONTROL_MARKERS = ("<|im_end|>", "<|endoftext|>", "<unk>", "<Action>", "</Action>")
GARBAGE_FRAGMENTS = ("atuur", "ludder", "packed", "tick", "postavim", "ochallenge")
FOREIGN_SCRIPTS = (
    "ARABIC",
    "CYRILLIC",
    "DEVANAGARI",
    "GREEK",
    "HEBREW",
    "THAI",
)


def reasons(text: str) -> list[str]:
    found: list[str] = []
    if any(marker in text for marker in CONTROL_MARKERS):
        found.append("特殊控制符泄漏")
    if any(fragment in text for fragment in GARBAGE_FRAGMENTS):
        found.append("固定乱码片段")
    if "\ufffd" in text:
        found.append("Unicode 替换字符")
    if any(
        any(script in unicodedata.name(ch, "") for script in FOREIGN_SCRIPTS)
        for ch in text
    ):
        found.append("异常外文脚本")
    if len(text) > 300:
        found.append("异常超长")
    if re.search(r"(.{2,12})\1{4,}", text):
        found.append("重复退化")
    return found


def main() -> None:
    paths = sorted(TRAJ_DIR.glob("*.json"))
    if not paths:
        paths = sorted(CHECKPOINT_DIR.glob("*.json"))
    records: list[tuple[str, int, str, list[str]]] = []
    for path in paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        turns = value.get("turn_records", value.get("full_turn_records", []))
        for turn in turns:
            text = str(turn.get("rationale", ""))
            records.append((path.name, int(turn.get("turn_id", 0)), text, reasons(text)))
    bad = [record for record in records if record[3]]
    counts = Counter(reason for *_, detected in records for reason in detected)
    lines = [
        "# LA-IQL seed 42 Rationale 乱码诊断",
        "",
        f"- 已检查 rationale：{len(records)} 条",
        f"- 检测到退化：{len(bad)} 条",
        f"- 退化率：{len(bad) / max(1, len(records)):.2%}",
        "",
        "## 退化类型计数",
        "",
        "| 类型 | 数量 |",
        "|---|---:|",
        *[f"| {name} | {count} |" for name, count in counts.most_common()],
        "",
        "## 样例",
        "",
    ]
    for filename, turn_id, text, detected in bad[:20]:
        escaped = text[:240].replace("\n", " ").replace("|", "\\|")
        lines.extend(
            [
                f"- `{filename}` turn {turn_id}（{'、'.join(detected)}）",
                f"  - `{escaped}`",
            ]
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已写入 {OUTPUT}")


if __name__ == "__main__":
    main()
