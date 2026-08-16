"""G1 interaction-pattern diversity evaluation.

Implements docs/plans/G1_LOW_RESOURCE_COMPLETE_TEST.md and writes the six required
artifacts under artifacts/g1 by default.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

from iqlearning.actions import END_INDEX, action_to_index, index_to_action

METRIC_VERSION = "g1-v1"
ACTION_SPACE_SIZE = 31
BOOTSTRAP_SEED = 20260731
BOOTSTRAP_SAMPLES = 10_000


def canonical_action(action: Any) -> str:
    if not isinstance(action, list):
        raise ValueError(f"action must be a list, got {action!r}")
    index = action_to_index(action)
    canonical = index_to_action(index)
    return "END" if index == END_INDEX else f"{canonical[0]}:{canonical[1]}"


def ngrams(sequence: list[str], n: int) -> list[tuple[str, ...]]:
    return [
        tuple(sequence[i : i + n])
        for i in range(max(0, len(sequence) - n + 1))
    ]


def distinct(sequence: list[str], n: int) -> float | None:
    grams = ngrams(sequence, n)
    return len(set(grams)) / len(grams) if grams else None


def cycle2_rate(sequence: list[str]) -> float | None:
    if len(sequence) < 4:
        return None
    hits = 0
    for a, b, c, d in zip(sequence, sequence[1:], sequence[2:], sequence[3:]):
        hits += int(a == c and b == d and a != b)
    return hits / (len(sequence) - 3)


def motif_metrics(sequence: list[str]) -> tuple[float, dict[str, int]]:
    covered: set[int] = set()
    counts = {"AAA": 0, "ABAB": 0, "ABCABC": 0}
    for i in range(max(0, len(sequence) - 2)):
        a, b, c = sequence[i : i + 3]
        if a == b == c:
            counts["AAA"] += 1
            covered.update(range(i, i + 3))
    for i in range(max(0, len(sequence) - 3)):
        a, b, c, d = sequence[i : i + 4]
        if a == c and b == d and a != b:
            counts["ABAB"] += 1
            covered.update(range(i, i + 4))
    for i in range(max(0, len(sequence) - 5)):
        a, b, c, d, e, f = sequence[i : i + 6]
        if (a, b, c) == (d, e, f) and len({a, b, c}) > 1:
            counts["ABCABC"] += 1
            covered.update(range(i, i + 6))
    rate = len(covered) / len(sequence) if sequence else 0.0
    return rate, counts


def entropy(sequence: list[str]) -> tuple[float, float]:
    if not sequence:
        return 0.0, 0.0
    counts = Counter(sequence)
    total = len(sequence)
    raw = -sum((count / total) * math.log(count / total) for count in counts.values())
    return raw, raw / math.log(ACTION_SPACE_SIZE)


def lesson_metrics(sequence: list[str]) -> dict[str, Any]:
    motif_rate, motif_counts = motif_metrics(sequence)
    entropy_raw, entropy_normalized = entropy(sequence)
    return {
        "length": len(sequence),
        "distinct_1": distinct(sequence, 1),
        "distinct_2": distinct(sequence, 2),
        "distinct_3": distinct(sequence, 3),
        "cycle2_rate": cycle2_rate(sequence),
        "motif_rate": motif_rate,
        "motif_AAA_count": motif_counts["AAA"],
        "motif_ABAB_count": motif_counts["ABAB"],
        "motif_ABCABC_count": motif_counts["ABCABC"],
        "entropy_raw": entropy_raw,
        "entropy_normalized": entropy_normalized,
    }


def file_sha256(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: str(p)):
        digest.update(str(path).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "not-a-git-repository"


def load_expert_sequences(data_dir: Path) -> dict[str, list[str]]:
    sequences: dict[str, list[str]] = {}
    for path in sorted(data_dir.glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"{path} must contain a JSON list")
        actions: list[str] = []
        for record in records:
            value = record.get("action")
            if not value:
                continue
            # The training target takes the first action for composite labels.
            actions.append(canonical_action(value[0]))
        sequences[path.stem] = actions
    if not sequences:
        raise RuntimeError(f"no expert sequences found in {data_dir}")
    return sequences


def validate_turn_records(trajectory: dict[str, Any], path: Path) -> None:
    records = trajectory.get("turn_records")
    if not isinstance(records, list):
        raise ValueError(f"{path}: missing turn_records")
    turn_ids = [record.get("turn_id") for record in records]
    expected = list(range(1, len(records) + 1))
    if turn_ids != expected:
        raise ValueError(f"{path}: invalid turn order {turn_ids!r}, expected {expected!r}")


def load_trajectory_dir(path: Path) -> tuple[dict[str, list[str]], dict[str, Any]]:
    sequences: dict[str, list[str]] = {}
    configs: list[dict[str, Any]] = []
    system_ids: set[str] = set()
    seeds: set[int] = set()
    for trajectory_path in sorted(path.glob("*.json")):
        trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
        validate_turn_records(trajectory, trajectory_path)
        actions = [
            canonical_action(record["selected_action"])
            for record in trajectory["turn_records"]
        ]
        lesson_id = str(trajectory.get("lesson_id", trajectory_path.stem))
        if lesson_id in sequences:
            raise ValueError(f"{path}: duplicate lesson_id {lesson_id}")
        sequences[lesson_id] = actions
        configs.append(trajectory.get("config", {}))
        system_ids.add(str(trajectory.get("system_id", path.name)))
        seeds.add(int(trajectory.get("generation_seed", 0)))
    if not sequences:
        raise RuntimeError(f"no trajectory JSON files found in {path}")
    return sequences, {
        "system_ids": sorted(system_ids),
        "seeds": sorted(seeds),
        "generation_configs": configs,
    }


def expert_top20(expert: dict[str, list[str]]) -> list[dict[str, Any]]:
    support: Counter[tuple[str, ...]] = Counter()
    occurrence: Counter[tuple[str, ...]] = Counter()
    for sequence in expert.values():
        patterns = ngrams(sequence, 2) + ngrams(sequence, 3)
        support.update(set(patterns))
        occurrence.update(patterns)
    ranked = sorted(
        support,
        key=lambda pattern: (-support[pattern], -occurrence[pattern], len(pattern), pattern),
    )[:20]
    return [
        {
            "rank": rank,
            "n": len(pattern),
            "pattern": list(pattern),
            "lesson_support": support[pattern],
            "occurrences": occurrence[pattern],
        }
        for rank, pattern in enumerate(ranked, start=1)
    ]


def coverage(sequences: Iterable[list[str]], patterns: list[tuple[str, ...]]) -> float:
    seen: set[tuple[str, ...]] = set()
    for sequence in sequences:
        seen.update(ngrams(sequence, 2))
        seen.update(ngrams(sequence, 3))
    return len(seen.intersection(patterns)) / len(patterns) if patterns else 0.0


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def summarize(
    rows: list[dict[str, Any]],
    sequences: dict[str, list[str]],
    patterns: list[tuple[str, ...]],
) -> dict[str, Any]:
    metrics = [
        "distinct_1",
        "distinct_2",
        "distinct_3",
        "cycle2_rate",
        "motif_rate",
        "entropy_raw",
        "entropy_normalized",
        "length",
    ]
    result: dict[str, Any] = {"lesson_count": len(rows)}
    for metric in metrics:
        values = [float(row[metric]) for row in rows if row[metric] is not None]
        result[metric] = {
            "valid_lessons": len(values),
            "macro_mean": mean(values) if values else None,
            "macro_std": pstdev(values) if values else None,
        }
    d2 = [float(row["distinct_2"]) for row in rows if row["distinct_2"] is not None]
    result["distinct_2_dispersion"] = {
        "variance": pstdev(d2) ** 2 if d2 else None,
        "q1": percentile(d2, 0.25),
        "median": percentile(d2, 0.5),
        "q3": percentile(d2, 0.75),
        "iqr": (
            percentile(d2, 0.75) - percentile(d2, 0.25)
            if d2
            else None
        ),
    }
    result["expert_pattern_coverage_at_20"] = coverage(sequences.values(), patterns)
    pooled = [token for sequence in sequences.values() for token in sequence]
    result["pooled"] = {
        "actions": len(pooled),
        "distinct_1": distinct(pooled, 1),
        "distinct_2": distinct(pooled, 2),
        "distinct_3": distinct(pooled, 3),
        "entropy_normalized": entropy(pooled)[1],
    }
    result["motif_counts"] = {
        key: sum(int(row[key]) for row in rows)
        for key in ("motif_AAA_count", "motif_ABAB_count", "motif_ABCABC_count")
    }
    return result


def paired_effect(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    sd = pstdev(values)
    return mean(values) / sd if sd > 0 else None


def bootstrap_p_value(draws: list[float]) -> float | None:
    if not draws:
        return None
    # 有限 Monte Carlo 检验采用 plus-one 校正，避免报告不可能的 p=0。
    # Phipson & Smyth (2010): permutation p-values should never be zero.
    denominator = len(draws) + 1
    non_positive = (sum(value <= 0 for value in draws) + 1) / denominator
    non_negative = (sum(value >= 0 for value in draws) + 1) / denominator
    return min(1.0, 2 * min(non_positive, non_negative))


def apply_holm(rows: list[dict[str, Any]]) -> None:
    # 多重比较族按指标定义：同一指标上的全部系统对共同控制 FWER。
    # 尤其是预注册主指标 distinct_2，需要对所有 baseline 两两比较统一校正，
    # 而不是在单个系统对内部把不同含义的指标混成一个仅含 5 项的校正族。
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["metric"], []).append(row)
    for family in grouped.values():
        ranked = sorted(
            (row for row in family if row.get("bootstrap_p_value") is not None),
            key=lambda row: row["bootstrap_p_value"],
        )
        running = 0.0
        count = len(ranked)
        for rank, row in enumerate(ranked):
            adjusted = min(1.0, (count - rank) * row["bootstrap_p_value"])
            running = max(running, adjusted)
            row["holm_adjusted_p"] = running
        for row in family:
            row.setdefault("holm_adjusted_p", None)


def bootstrap_comparisons(
    systems: dict[str, dict[str, list[str]]],
    patterns: list[tuple[str, ...]],
    *,
    samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    labels = sorted(systems)
    if len(labels) < 2:
        return []
    rng = random.Random(seed)
    output: list[dict[str, Any]] = []
    scalar_metrics = ("distinct_2", "cycle2_rate", "motif_rate", "entropy_normalized")
    for left_index, left in enumerate(labels):
        for right in labels[left_index + 1 :]:
            shared = sorted(set(systems[left]).intersection(systems[right]))
            if not shared:
                continue
            cached = {
                label: {lesson: lesson_metrics(systems[label][lesson]) for lesson in shared}
                for label in (left, right)
            }
            for metric in scalar_metrics:
                valid = [
                    lesson
                    for lesson in shared
                    if cached[left][lesson][metric] is not None
                    and cached[right][lesson][metric] is not None
                ]
                differences = [
                    float(cached[left][lesson][metric]) - float(cached[right][lesson][metric])
                    for lesson in valid
                ]
                draws = []
                if valid:
                    for _ in range(samples):
                        sampled = [rng.choice(valid) for _ in valid]
                        draws.append(
                            mean(
                                float(cached[left][lesson][metric])
                                - float(cached[right][lesson][metric])
                                for lesson in sampled
                            )
                        )
                output.append(
                    {
                        "system_a": left,
                        "system_b": right,
                        "metric": metric,
                        "lessons": len(valid),
                        "mean_difference_a_minus_b": mean(differences) if differences else None,
                        "ci95_low": percentile(draws, 0.025),
                        "ci95_high": percentile(draws, 0.975),
                        "paired_standardized_effect": paired_effect(differences),
                        "bootstrap_p_value": bootstrap_p_value(draws),
                    }
                )

            coverage_draws: list[float] = []
            for _ in range(samples):
                sampled = [rng.choice(shared) for _ in shared]
                left_sequences = [systems[left][lesson] for lesson in sampled]
                right_sequences = [systems[right][lesson] for lesson in sampled]
                coverage_draws.append(
                    coverage(left_sequences, patterns) - coverage(right_sequences, patterns)
                )
            output.append(
                {
                    "system_a": left,
                    "system_b": right,
                    "metric": "expert_pattern_coverage_at_20",
                    "lessons": len(shared),
                    "mean_difference_a_minus_b": (
                        coverage(systems[left].values(), patterns)
                        - coverage(systems[right].values(), patterns)
                    ),
                    "ci95_low": percentile(coverage_draws, 0.025),
                    "ci95_high": percentile(coverage_draws, 0.975),
                    "paired_standardized_effect": None,
                    "bootstrap_p_value": bootstrap_p_value(coverage_draws),
                }
            )
    apply_holm(output)
    return output


def split_run_label(label: str) -> tuple[str, int]:
    if "@" not in label:
        raise ValueError(f"formal source label must use SYSTEM@SEED: {label!r}")
    system, raw_seed = label.rsplit("@", 1)
    return system, int(raw_seed)


def summarize_across_seeds(run_aggregates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for label, aggregate in run_aggregates.items():
        system, seed = split_run_label(label)
        grouped.setdefault(system, []).append((seed, aggregate))
    result: dict[str, Any] = {}
    metric_names = (
        "distinct_1",
        "distinct_2",
        "distinct_3",
        "cycle2_rate",
        "motif_rate",
        "entropy_normalized",
    )
    for system, runs in grouped.items():
        runs.sort()
        item: dict[str, Any] = {
            "seeds": [seed for seed, _ in runs],
            "lesson_count_per_seed": [run["lesson_count"] for _, run in runs],
        }
        for metric in metric_names:
            values = [float(run[metric]["macro_mean"]) for _, run in runs]
            item[metric] = {
                "seed_values": values,
                "mean_across_seeds": mean(values),
                "std_across_seeds": pstdev(values),
            }
        coverage_values = [
            float(run["expert_pattern_coverage_at_20"]) for _, run in runs
        ]
        item["expert_pattern_coverage_at_20"] = {
            "seed_values": coverage_values,
            "mean_across_seeds": mean(coverage_values),
            "std_across_seeds": pstdev(coverage_values),
        }
        result[system] = item
    return result


def formal_paired_bootstrap(
    run_sequences: dict[str, dict[str, list[str]]],
    patterns: list[tuple[str, ...]],
    *,
    samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    nested: dict[str, dict[int, dict[str, list[str]]]] = {}
    for label, sequences in run_sequences.items():
        system, run_seed = split_run_label(label)
        nested.setdefault(system, {})[run_seed] = sequences
    systems = sorted(nested)
    if len(systems) < 2:
        return []
    rng = random.Random(seed)
    output: list[dict[str, Any]] = []
    for left_index, left in enumerate(systems):
        for right in systems[left_index + 1 :]:
            shared_seeds = sorted(set(nested[left]).intersection(nested[right]))
            if len(shared_seeds) < 3:
                raise ValueError(
                    f"formal comparison {left} vs {right} requires at least 3 shared seeds: "
                    f"{shared_seeds}"
                )
            lesson_sets = [
                set(nested[system][run_seed])
                for system in (left, right)
                for run_seed in shared_seeds
            ]
            shared_lessons = sorted(set.intersection(*lesson_sets))
            if not shared_lessons:
                raise ValueError(f"formal runs have no shared lessons: {left} vs {right}")
            cached = {
                system: {
                    run_seed: {
                        lesson: lesson_metrics(nested[system][run_seed][lesson])
                        for lesson in shared_lessons
                    }
                    for run_seed in shared_seeds
                }
                for system in (left, right)
            }
            for metric in ("distinct_2", "cycle2_rate", "motif_rate", "entropy_normalized"):
                per_lesson = [
                    mean(
                        float(cached[left][run_seed][lesson][metric])
                        - float(cached[right][run_seed][lesson][metric])
                        for run_seed in shared_seeds
                    )
                    for lesson in shared_lessons
                ]
                draws = [mean(rng.choice(per_lesson) for _ in per_lesson) for _ in range(samples)]
                output.append(
                    {
                        "system_a": left,
                        "system_b": right,
                        "metric": metric,
                        "seeds": "|".join(map(str, shared_seeds)),
                        "lesson_clusters": len(shared_lessons),
                        "mean_difference_a_minus_b": mean(per_lesson),
                        "ci95_low": percentile(draws, 0.025),
                        "ci95_high": percentile(draws, 0.975),
                        "paired_standardized_effect": paired_effect(per_lesson),
                        "bootstrap_p_value": bootstrap_p_value(draws),
                    }
                )

            coverage_draws: list[float] = []
            for _ in range(samples):
                sampled = [rng.choice(shared_lessons) for _ in shared_lessons]
                coverage_draws.append(
                    mean(
                        coverage([nested[left][run_seed][lesson] for lesson in sampled], patterns)
                        - coverage([nested[right][run_seed][lesson] for lesson in sampled], patterns)
                        for run_seed in shared_seeds
                    )
                )
            output.append(
                {
                    "system_a": left,
                    "system_b": right,
                    "metric": "expert_pattern_coverage_at_20",
                    "seeds": "|".join(map(str, shared_seeds)),
                    "lesson_clusters": len(shared_lessons),
                    "mean_difference_a_minus_b": mean(
                        coverage(nested[left][run_seed].values(), patterns)
                        - coverage(nested[right][run_seed].values(), patterns)
                        for run_seed in shared_seeds
                    ),
                    "ci95_low": percentile(coverage_draws, 0.025),
                    "ci95_high": percentile(coverage_draws, 0.975),
                    "paired_standardized_effect": None,
                    "bootstrap_p_value": bootstrap_p_value(coverage_draws),
                }
            )
    apply_holm(output)
    return output


def unit_tests() -> list[str]:
    checks: list[tuple[str, bool]] = []
    checks.append(("AAAA distinct-2", math.isclose(distinct(["A"] * 4, 2) or 0, 1 / 3)))
    checks.append(("AAAA cycle-2 excludes identical pair", cycle2_rate(["A"] * 4) == 0))
    checks.append(("ABAB distinct-2", math.isclose(distinct(list("ABAB"), 2) or 0, 2 / 3)))
    checks.append(("ABAB cycle-2", cycle2_rate(list("ABAB")) == 1))
    checks.append(("ABCD local diversity", distinct(list("ABCD"), 2) == 1))
    checks.append(("short sequence missing D2", distinct(["A"], 2) is None))
    renamed = {"A": "x", "B": "y"}
    base = list("ABABABAB")
    mapped = [renamed[token] for token in base]
    checks.append(("renaming invariance D2", distinct(base, 2) == distinct(mapped, 2)))
    checks.append(("renaming invariance cycle", cycle2_rate(base) == cycle2_rate(mapped)))
    checks.append(("repeated ABAB cycle does not decrease", cycle2_rate(base) == 1))

    fake = {"turn_records": [{"turn_id": 2}, {"turn_id": 1}]}
    try:
        validate_turn_records(fake, Path("synthetic.json"))
        order_failed = False
    except ValueError:
        order_failed = True
    checks.append(("shuffled turn order rejected", order_failed))

    try:
        canonical_action(["unknown", "label"])
        unknown_failed = False
    except ValueError:
        unknown_failed = True
    checks.append(("unknown action rejected", unknown_failed))

    failures = [name for name, passed in checks if not passed]
    lines = [f"{'PASS' if passed else 'FAIL'}: {name}" for name, passed in checks]
    lines.append(f"\n{len(checks) - len(failures)}/{len(checks)} tests passed")
    if failures:
        raise AssertionError(f"G1 unit tests failed: {failures}")
    return lines


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_sources(values: list[str]) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"source must use LABEL=PATH syntax: {value!r}")
        label, raw_path = value.split("=", 1)
        if not label or label in sources:
            raise ValueError(f"invalid or duplicate source label: {label!r}")
        sources[label] = Path(raw_path)
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="trajectory source as LABEL=PATH; may be repeated",
    )
    parser.add_argument("--expert-train-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/g1"))
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    sources = parse_sources(args.source)
    if not sources:
        sources = {
            "sft_bc": Path("traj_baselines/sft_bc"),
            "direct_role_llm": Path("traj_baselines/direct_role_llm"),
        }
    formal_mode = bool(sources) and all("@" in label for label in sources)

    expert_files = sorted(args.expert_train_dir.glob("*.json"))
    expert = load_expert_sequences(args.expert_train_dir)
    top20_records = expert_top20(expert)
    top20 = [tuple(record["pattern"]) for record in top20_records]
    system_sequences: dict[str, dict[str, list[str]]] = {}
    source_metadata: dict[str, Any] = {}
    lesson_rows: list[dict[str, Any]] = []
    aggregates: dict[str, Any] = {}
    trajectory_files: list[Path] = []

    for label, source in sources.items():
        sequences, metadata = load_trajectory_dir(source)
        if formal_mode:
            expected_system, expected_seed = split_run_label(label)
            if metadata["system_ids"] != [expected_system]:
                raise ValueError(
                    f"{label}: trajectory system IDs {metadata['system_ids']} "
                    f"do not match {expected_system!r}"
                )
            if metadata["seeds"] != [expected_seed]:
                raise ValueError(
                    f"{label}: trajectory seeds {metadata['seeds']} "
                    f"do not match {expected_seed}"
                )
        else:
            expected_system = label
            expected_seed = metadata["seeds"][0] if len(metadata["seeds"]) == 1 else "mixed"
        system_sequences[label] = sequences
        source_metadata[label] = {"path": str(source), **metadata}
        trajectory_files.extend(sorted(source.glob("*.json")))
        rows = [
            {
                "metric_version": METRIC_VERSION,
                "run": label,
                "system": expected_system,
                "seed": expected_seed,
                "lesson_id": lesson_id,
                **lesson_metrics(sequence),
            }
            for lesson_id, sequence in sorted(sequences.items())
        ]
        lesson_rows.extend(rows)
        aggregates[label] = summarize(rows, sequences, top20)

    data_hash = file_sha256(expert_files)
    trajectory_hash = file_sha256(trajectory_files)
    code_files = [
        Path("scripts/evaluation/evaluate_g1.py"),
        Path("baselines/g1_baselines.py"),
        Path("baselines/statistical_baselines.py"),
        Path("baselines/educhat_baseline.py"),
        Path("baselines/evaluate_formal_100.py"),
        Path("baselines/render_formal_100.py"),
        Path("baselines/audit_formal_100.py"),
        Path("iqlearning/actions.py"),
        Path("iqlearning/data.py"),
        Path("iqlearning/model.py"),
        Path("scripts/inference/prompts.py"),
    ]
    code_hash = file_sha256([path for path in code_files if path.is_file()])
    commit = git_commit()
    common_metadata = {
        "metric_version": METRIC_VERSION,
        "data_hash": data_hash,
        "trajectory_hash": trajectory_hash,
        "code_hash": code_hash,
        "commit": commit,
    }
    for row in lesson_rows:
        row.update(common_metadata)
    if formal_mode:
        comparisons = formal_paired_bootstrap(
            system_sequences,
            top20,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        systems_across_seeds = summarize_across_seeds(aggregates)
    else:
        comparisons = bootstrap_comparisons(
            system_sequences,
            top20,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        systems_across_seeds = {}
    for row in comparisons:
        row.update(common_metadata)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **common_metadata,
        "action_space_size": ACTION_SPACE_SIZE,
        "expert_train_dir": str(args.expert_train_dir),
        "sources": source_metadata,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "primary_metric": "distinct_2",
        "pattern_ns": [2, 3],
        "expert_pattern_k": 20,
        "aggregation": "macro_by_lesson",
        "formal_mode": formal_mode,
        "cross_seed_summary": "mean_and_population_std_of_seed_macro_means",
        "formal_bootstrap_unit": "lesson_cluster_with_all_shared_seeds",
        "multiple_testing_correction": "Holm within each metric across all system pairs",
    }
    (args.output_dir / "metric_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "expert_patterns_top20.json").write_text(
        json.dumps(
            {**common_metadata, "patterns": top20_records},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_csv(args.output_dir / "lesson_metrics.csv", lesson_rows)
    (args.output_dir / "aggregate_metrics.json").write_text(
        json.dumps(
            {
                **common_metadata,
                "runs": aggregates,
                "systems_across_seeds": systems_across_seeds,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_csv(args.output_dir / "paired_bootstrap.csv", comparisons)
    if formal_mode:
        paper_rows: list[dict[str, Any]] = []
        for system, summary in sorted(systems_across_seeds.items()):
            row: dict[str, Any] = {
                "system": system,
                "seeds": "|".join(map(str, summary["seeds"])),
                "lessons_per_seed": summary["lesson_count_per_seed"][0],
            }
            for metric in (
                "distinct_1",
                "distinct_2",
                "distinct_3",
                "cycle2_rate",
                "motif_rate",
                "entropy_normalized",
                "expert_pattern_coverage_at_20",
            ):
                row[f"{metric}_mean"] = summary[metric]["mean_across_seeds"]
                row[f"{metric}_std"] = summary[metric]["std_across_seeds"]
            paper_rows.append(row)
        write_csv(args.output_dir / "paper_baseline_table.csv", paper_rows)
    report = unit_tests()
    (args.output_dir / "unit_test_report.txt").write_text(
        "\n".join([*(f"{key}: {value}" for key, value in common_metadata.items()), "", *report]),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "artifacts": str(args.output_dir),
                "runs": sorted(aggregates),
                "systems_across_seeds": systems_across_seeds,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
