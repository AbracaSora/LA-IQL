"""Replace the canonical formal split data with a validated rationale rewrite.

The frozen lesson membership is read from ``artifacts/g1_formal/split_manifest.json``;
this command never re-samples lessons.  ``expert_data`` and the repository-level
``data`` directory remain unchanged for provenance and recovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REWRITE_ROOT = ROOT / "artifacts" / "rationale_rewrite_deepseek"
DEFAULT_SPLIT_ROOT = ROOT / "artifacts" / "g1_formal"
DEFAULT_ORIGINAL_DATA = ROOT / "data"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collection_sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def validate_file(original_path: Path, rewritten_path: Path) -> dict[str, int]:
    original = json.loads(original_path.read_text(encoding="utf-8"))
    rewritten = json.loads(rewritten_path.read_text(encoding="utf-8"))
    if not isinstance(original, list) or not isinstance(rewritten, list):
        raise ValueError(f"both files must contain JSON lists: {original_path.name}")
    if len(original) != len(rewritten):
        raise ValueError(
            f"record count changed in {original_path.name}: {len(original)} -> {len(rewritten)}"
        )
    changed_explanations = 0
    non_explanation_mismatches = 0
    empty_rewritten_explanations = 0
    for index, (before, after) in enumerate(zip(original, rewritten)):
        if not isinstance(before, dict) or not isinstance(after, dict):
            raise ValueError(f"record {index} is not an object in {original_path.name}")
        if set(before) != set(after):
            raise ValueError(f"schema changed at record {index} in {original_path.name}")
        if before.get("explanation") != after.get("explanation"):
            changed_explanations += 1
        if not str(after.get("explanation") or "").strip():
            empty_rewritten_explanations += 1
        before_without = {key: value for key, value in before.items() if key != "explanation"}
        after_without = {key: value for key, value in after.items() if key != "explanation"}
        if canonical(before_without) != canonical(after_without):
            non_explanation_mismatches += 1
    if non_explanation_mismatches:
        raise ValueError(
            f"{original_path.name} changed {non_explanation_mismatches} non-explanation records"
        )
    return {
        "records": len(original),
        "changed_explanations": changed_explanations,
        "empty_rewritten_explanations": empty_rewritten_explanations,
        "non_explanation_mismatches": non_explanation_mismatches,
    }


def backup_once(path: Path, suffix: str) -> None:
    if not path.is_file():
        return
    destination = path.with_name(path.stem + suffix + path.suffix)
    if not destination.exists():
        shutil.copy2(path, destination)


def materialize(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = args.split_root / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lessons = manifest.get("lessons")
    if not isinstance(lessons, list) or len(lessons) != 50:
        raise ValueError("the frozen split manifest must contain exactly 50 lessons")
    expected_files = {str(item["file"]) for item in lessons}
    rewritten_files = {path.name: path for path in args.rewritten_data.glob("*.json")}
    original_files = {path.name: path for path in args.original_data.glob("*.json")}
    if set(rewritten_files) != expected_files:
        raise ValueError(
            f"rewritten filename set differs from frozen manifest: "
            f"{sorted(set(rewritten_files) ^ expected_files)}"
        )
    if set(original_files) != expected_files:
        raise ValueError(
            f"original filename set differs from frozen manifest: "
            f"{sorted(set(original_files) ^ expected_files)}"
        )

    stats_by_file: dict[str, dict[str, int]] = {}
    totals: Counter[str] = Counter()
    for name in sorted(expected_files):
        stats = validate_file(original_files[name], rewritten_files[name])
        stats_by_file[name] = stats
        totals.update(stats)
    if totals["changed_explanations"] <= 0:
        raise ValueError("rewrite contains no changed explanations")

    split_files: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for lesson in lessons:
        split = str(lesson.get("split"))
        if split not in split_files:
            raise ValueError(f"unknown split {split!r}")
        split_files[split].append(str(lesson["file"]))
    expected_counts = {"train": 35, "validation": 5, "test": 10}
    observed_counts = {split: len(files) for split, files in split_files.items()}
    if observed_counts != expected_counts:
        raise ValueError(f"frozen split counts changed: {observed_counts}")

    # Refuse to overwrite unexpected material. Existing canonical split files must
    # still be byte-identical to either the original source or this same rewrite.
    for split, names in split_files.items():
        target_dir = args.split_root / "splits" / split / "data"
        existing_names = {path.name for path in target_dir.glob("*.json")}
        if existing_names != set(names):
            raise ValueError(f"unexpected files in {target_dir}: {sorted(existing_names ^ set(names))}")
        for name in names:
            target = target_dir / name
            target_hash = file_sha256(target)
            allowed = {file_sha256(original_files[name]), file_sha256(rewritten_files[name])}
            if target_hash not in allowed:
                raise ValueError(f"refusing to overwrite independently modified split file: {target}")

    for name in (
        "split_manifest.json",
        "split_manifest.csv",
        "split_audit.json",
        "split_audit.md",
    ):
        backup_once(args.split_root / name, ".pre_deepseek_rewrite")

    for split, names in split_files.items():
        target_dir = args.split_root / "splits" / split / "data"
        for name in names:
            atomic_copy(rewritten_files[name], target_dir / name)

    rewrite_manifest_path = args.rewrite_root / "rewrite_manifest.json"
    rewrite_quality_path = args.rewrite_root / "rewrite_quality_report.json"
    rewrite_manifest = json.loads(rewrite_manifest_path.read_text(encoding="utf-8"))
    if int(rewrite_manifest.get("records", -1)) != totals["changed_explanations"]:
        raise ValueError(
            "rewrite manifest record count does not match changed explanation count: "
            f"{rewrite_manifest.get('records')} != {totals['changed_explanations']}"
        )
    original_hash = collection_sha256(list(original_files.values()))
    rewritten_hash = collection_sha256(list(rewritten_files.values()))
    expert_paths = sorted((args.split_root / "splits" / "train" / "expert_data").glob("*.json"))
    expert_paths += sorted((args.split_root / "splits" / "validation" / "expert_data").glob("*.json"))
    expert_paths += sorted((args.split_root / "splits" / "test" / "expert_data").glob("*.json"))
    expert_hash = collection_sha256(expert_paths)
    combined_digest = hashlib.sha256(
        bytes.fromhex(rewritten_hash) + bytes.fromhex(expert_hash)
    ).hexdigest()
    already_materialized = manifest.get("data_variant") == "rationale_rewrite_deepseek"
    previous_version = (
        manifest.get("parent_split_version") if already_materialized else manifest.get("split_version")
    )
    previous_source_hash = (
        manifest.get("parent_source_hash") if already_materialized else manifest.get("source_hash")
    )
    materialized_at = (
        manifest.get("materialized_at")
        if already_materialized
        else datetime.now(timezone.utc).isoformat()
    )
    manifest.update(
        {
            "split_version": "g1-formal-v1-deepseek-rationale-rewrite-v1",
            "parent_split_version": previous_version,
            "parent_source_hash": previous_source_hash,
            "source_hash": combined_digest,
            "data_variant": "rationale_rewrite_deepseek",
            "original_data_sha256": original_hash,
            "rewritten_data_sha256": rewritten_hash,
            "expert_data_sha256": expert_hash,
            "rewrite_manifest": str(rewrite_manifest_path.relative_to(ROOT)),
            "rewrite_manifest_sha256": file_sha256(rewrite_manifest_path),
            "rewrite_quality_report": str(rewrite_quality_path.relative_to(ROOT)),
            "rewrite_quality_report_sha256": file_sha256(rewrite_quality_path),
            "rewrite_run_fingerprint": rewrite_manifest.get("run_fingerprint"),
            "materialized_at": materialized_at,
        }
    )
    atomic_write_json(manifest_path, manifest)

    audit_path = args.split_root / "split_audit.json"
    old_audit_backup = args.split_root / "split_audit.pre_deepseek_rewrite.json"
    old_audit = (
        json.loads(old_audit_backup.read_text(encoding="utf-8"))
        if old_audit_backup.is_file()
        else {}
    )
    audit = {
        **old_audit,
        "source_hash": combined_digest,
        "split_version": manifest["split_version"],
        "data_variant": manifest["data_variant"],
        "split_counts": observed_counts,
        "record_count": totals["records"],
        "changed_explanation_count": totals["changed_explanations"],
        "empty_rewritten_explanation_count": totals["empty_rewritten_explanations"],
        "non_explanation_mismatch_count": totals["non_explanation_mismatches"],
        "original_data_sha256": original_hash,
        "rewritten_data_sha256": rewritten_hash,
        "expert_data_sha256": expert_hash,
        "rewrite_manifest_sha256": manifest["rewrite_manifest_sha256"],
        "lesson_membership_reused": True,
        "root_original_data_preserved": True,
    }
    atomic_write_json(audit_path, audit)
    report = [
        "# G1 DeepSeek rationale 重写数据切分审计",
        "",
        f"- 切分版本：`{manifest['split_version']}`",
        f"- 冻结 lesson 成员保持不变：train={observed_counts['train']}，validation={observed_counts['validation']}，test={observed_counts['test']}。",
        f"- 总记录数：{totals['records']}。",
        f"- explanation 发生变化的记录：{totals['changed_explanations']}。",
        f"- 空 explanation：{totals['empty_rewritten_explanations']}。",
        f"- explanation 之外字段不一致：{totals['non_explanation_mismatches']}。",
        f"- 重写数据 SHA-256：`{rewritten_hash}`",
        "- 根目录 `data/` 保留为重写前来源；正式流程使用 `artifacts/g1_formal/splits/*/data`。",
    ]
    (args.split_root / "split_audit.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rewrite-root", type=Path, default=DEFAULT_REWRITE_ROOT)
    parser.add_argument("--rewritten-data", type=Path)
    parser.add_argument("--original-data", type=Path, default=DEFAULT_ORIGINAL_DATA)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    args = parser.parse_args()
    if args.rewritten_data is None:
        args.rewritten_data = args.rewrite_root / "data"
    report = materialize(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
