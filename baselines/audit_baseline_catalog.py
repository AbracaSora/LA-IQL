"""Validate the machine-readable baseline catalog without running experiments."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "baselines" / "catalog" / "baseline_catalog.json"
ALLOWED_STATUS = {
    "formal_complete",
    "short_complete",
    "partial",
    "implemented",
    "blocked",
    "reference",
}
ALLOWED_GOALS = {"G1", "G2", "G3", "G4"}


def require(condition: bool, message: str, checks: list[str]) -> None:
    if not condition:
        raise RuntimeError(message)
    checks.append(message)


def main() -> None:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    entries = catalog["baselines"]
    checks: list[str] = []

    ids = [entry["id"] for entry in entries]
    require(len(ids) == len(set(ids)), "baseline id 唯一", checks)
    require(bool(entries), "注册表非空", checks)

    categories = set(catalog["categories"])
    for entry in entries:
        baseline_id = entry["id"]
        require(entry["category"] in categories, f"{baseline_id}: 类别已定义", checks)
        require(entry["status"] in ALLOWED_STATUS, f"{baseline_id}: 状态合法", checks)
        require(set(entry["goals"]) <= ALLOWED_GOALS, f"{baseline_id}: goal 合法", checks)
        require(isinstance(entry["g3_eligible"], bool), f"{baseline_id}: G3 资格为布尔值", checks)

        implementation = ROOT / entry["implementation"]
        require(implementation.is_file(), f"{baseline_id}: 实现入口存在", checks)

        for field in ("trajectory_roots", "checkpoint_roots"):
            require(isinstance(entry[field], list), f"{baseline_id}: {field} 为列表", checks)
            for relative_path in entry[field]:
                require((ROOT / relative_path).exists(), f"{baseline_id}: 已登记路径存在 {relative_path}", checks)

    print(f"PASS: {len(entries)} 个条目，{len(checks)} 项 baseline 分类归档检查通过")


if __name__ == "__main__":
    main()
