"""Create the frozen lesson-level split used by the formal G1 baseline run."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SEED = 20260731
SMOKE_ONLY_IDS = {"4703", "4707"}
DATA_DIR = Path("data")
EXPERT_DIR = Path("expert_data")
OUTPUT_ROOT = Path("artifacts/g1_formal")


def sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def action_label(action: list[list[str]]) -> str:
    first = action[0]
    return "END" if first == ["END"] else ":".join(first)


def load_lessons() -> list[dict[str, Any]]:
    lessons: list[dict[str, Any]] = []
    for expert_path in sorted(EXPERT_DIR.glob("*.json")):
        data_path = DATA_DIR / expert_path.name
        if not data_path.is_file():
            raise FileNotFoundError(data_path)
        expert = json.loads(expert_path.read_text(encoding="utf-8"))
        records = json.loads(data_path.read_text(encoding="utf-8"))
        lesson_id = str(expert["id"])
        lessons.append(
            {
                "lesson_id": lesson_id,
                "file": expert_path.name,
                "name": expert.get("name", ""),
                "subject": expert.get("subject", ""),
                "stage": expert.get("stage", ""),
                "grade": expert.get("grade", ""),
                "stratum": f"{expert.get('subject', '')}|{expert.get('stage', '')}",
                "turns": len(expert.get("transcript", [])),
                "transitions": len(records),
                "actions": [action_label(record["action"]) for record in records if record.get("action")],
            }
        )
    if len(lessons) != 50:
        raise RuntimeError(f"expected 50 lessons, found {len(lessons)}")
    return lessons


def assign_split(lessons: list[dict[str, Any]]) -> None:
    rng = random.Random(SEED)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lesson in lessons:
        groups[lesson["stratum"]].append(lesson)

    test_ids: set[str] = set()
    for stratum in sorted(groups):
        candidates = list(groups[stratum])
        rng.shuffle(candidates)
        candidates.sort(key=lambda item: item["lesson_id"] in SMOKE_ONLY_IDS)
        count = max(1, int(len(candidates) * 0.2))
        test_ids.update(item["lesson_id"] for item in candidates[:count])
    if len(test_ids) != 10:
        raise RuntimeError(f"expected 10 test lessons, selected {len(test_ids)}")
    if test_ids & SMOKE_ONLY_IDS:
        raise RuntimeError("previously inspected smoke lessons must not enter formal test")

    remaining = [lesson for lesson in lessons if lesson["lesson_id"] not in test_ids]
    rng.shuffle(remaining)
    # Greedily choose five validation lessons while favoring distinct strata.
    validation: list[dict[str, Any]] = []
    seen_strata: set[str] = set()
    for lesson in remaining:
        if lesson["stratum"] not in seen_strata:
            validation.append(lesson)
            seen_strata.add(lesson["stratum"])
        if len(validation) == 5:
            break
    if len(validation) < 5:
        validation.extend(item for item in remaining if item not in validation)
        validation = validation[:5]
    validation_ids = {item["lesson_id"] for item in validation}

    for lesson in lessons:
        if lesson["lesson_id"] in test_ids:
            lesson["split"] = "test"
        elif lesson["lesson_id"] in validation_ids:
            lesson["split"] = "validation"
        else:
            lesson["split"] = "train"


def materialize(lessons: list[dict[str, Any]]) -> None:
    for split in ("train", "validation", "test"):
        for kind, source in (("data", DATA_DIR), ("expert_data", EXPERT_DIR)):
            destination = OUTPUT_ROOT / "splits" / split / kind
            destination.mkdir(parents=True, exist_ok=True)
            for lesson in lessons:
                if lesson["split"] == split:
                    shutil.copy2(source / lesson["file"], destination / lesson["file"])


def main() -> None:
    lessons = load_lessons()
    assign_split(lessons)
    materialize(lessons)

    source_files = sorted(DATA_DIR.glob("*.json")) + sorted(EXPERT_DIR.glob("*.json"))
    snapshot_hash = sha256(source_files)
    manifest = {
        "split_version": "g1-formal-v1",
        "split_seed": SEED,
        "source_hash": snapshot_hash,
        "unit": "lesson",
        "stratification": "subject|stage",
        "counts": dict(Counter(lesson["split"] for lesson in lessons)),
        "previously_inspected_smoke_lessons_excluded_from_test": sorted(SMOKE_ONLY_IDS),
        "lessons": [
            {key: value for key, value in lesson.items() if key != "actions"}
            for lesson in sorted(lessons, key=lambda item: item["lesson_id"])
        ],
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (OUTPUT_ROOT / "split_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        fields = [
            "lesson_id",
            "file",
            "name",
            "subject",
            "stage",
            "grade",
            "stratum",
            "turns",
            "transitions",
            "split",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {key: lesson[key] for key in fields}
            for lesson in sorted(lessons, key=lambda item: item["lesson_id"])
        )

    split_actions: dict[str, Counter[str]] = {}
    for split in ("train", "validation", "test"):
        split_actions[split] = Counter(
            action
            for lesson in lessons
            if lesson["split"] == split
            for action in lesson["actions"]
        )
    all_actions = sorted(set().union(*(counter.keys() for counter in split_actions.values())))
    zero_test = [action for action in all_actions if split_actions["test"][action] == 0]
    overlap = {
        left + "_" + right: sorted(
            {lesson["lesson_id"] for lesson in lessons if lesson["split"] == left}
            & {lesson["lesson_id"] for lesson in lessons if lesson["split"] == right}
        )
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    }
    audit = {
        "source_hash": snapshot_hash,
        "split_counts": manifest["counts"],
        "lesson_overlap": overlap,
        "action_counts": {
            split: dict(counter.most_common()) for split, counter in split_actions.items()
        },
        "zero_support_actions_in_test": zero_test,
    }
    (OUTPUT_ROOT / "split_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# G1 正式实验数据切分审计",
        "",
        f"- 切分版本：`g1-formal-v1`",
        f"- 切分随机种子：`{SEED}`",
        f"- 数据快照 SHA-256：`{snapshot_hash}`",
        f"- 课例数：训练 {manifest['counts']['train']}，验证 {manifest['counts']['validation']}，测试 {manifest['counts']['test']}。",
        "- 切分单位：lesson；所有转移和窗口继承所属 lesson 的切分。",
        "- 分层字段：学科与学段。",
        f"- 已查看的冒烟课例 `{', '.join(sorted(SMOKE_ONLY_IDS))}` 已排除在正式测试集之外。",
        f"- 训练/验证、训练/测试、验证/测试的 lesson 交集均为 0。",
        f"- 测试集零支持动作类别数：{len(zero_test)}。",
        "",
        "该 manifest 在任何正式测试结果生成前创建。后续正式运行必须复用该文件，禁止根据结果调整测试成员。",
    ]
    (OUTPUT_ROOT / "split_audit.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
