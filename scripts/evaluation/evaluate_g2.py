"""G2 expert-pattern alignment evaluation for ACL-style experiments.

The primary endpoint is paired held-out lesson action-bigram Jensen--Shannon
divergence.  Secondary trajectory endpoints are pooled bigram JSD, weighted
transition-row JSD, and generated bigram/trigram expert support.  The script
uses only the frozen training split to construct support sets and compares
systems on shared held-out lessons.

Example::

    python -m scripts.evaluation.evaluate_g2 --expert-train-dir artifacts/g1_formal/splits/train/data \
      --expert-eval-dir artifacts/g1_formal/splits/test/data \
      --source markov_1@42=traj_baselines/formal_100/markov_1/seed42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

from iqlearning.actions import END_INDEX, action_to_index, index_to_action
from scripts.evaluation.evaluate_g1 import file_sha256, git_commit, load_trajectory_dir

METRIC_VERSION = "g2-v2"
ACTION_COUNT = 31
PRIMARY_ALPHA = 0.5
SENSITIVITY_ALPHAS = (0.0, 0.1, 1.0)
BOOTSTRAP_SEED = 20260801
BOOTSTRAP_SAMPLES = 10_000


def canonical_action(value: Any) -> str:
    if isinstance(value, str):
        if value == "END":
            return value
        raise ValueError(f"non-canonical action string: {value!r}")
    if not isinstance(value, list):
        raise ValueError(f"action must be a list, got {value!r}")
    index = action_to_index(value)
    action = index_to_action(index)
    return "END" if index == END_INDEX else f"{action[0]}:{action[1]}"


ACTION_VOCAB = tuple(canonical_action(index_to_action(i)) for i in range(ACTION_COUNT))
BIGRAM_VOCAB = tuple((a, b) for a in ACTION_VOCAB for b in ACTION_VOCAB)


def ngrams(sequence: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(sequence[i : i + n]) for i in range(max(0, len(sequence) - n + 1))]


def probability_vector(
    counts: Counter[Any], vocab: Iterable[Any], alpha: float
) -> list[float]:
    items = tuple(vocab)
    total = float(sum(counts.get(item, 0) for item in items) + alpha * len(items))
    if total <= 0:
        return [0.0] * len(items)
    return [(counts.get(item, 0) + alpha) / total for item in items]


def js_divergence(p: list[float], q: list[float]) -> float:
    if len(p) != len(q):
        raise ValueError("JSD vectors must have equal length")
    if not p:
        return 0.0
    value = 0.0
    for pi, qi in zip(p, q):
        mi = 0.5 * (pi + qi)
        if pi > 0:
            value += 0.5 * pi * math.log2(pi / mi)
        if qi > 0:
            value += 0.5 * qi * math.log2(qi / mi)
    return value


def bigram_js(expert: list[str], generated: list[str], alpha: float) -> float | None:
    if len(expert) < 2 or len(generated) < 2:
        return None
    return js_divergence(
        probability_vector(Counter(ngrams(expert, 2)), BIGRAM_VOCAB, alpha),
        probability_vector(Counter(ngrams(generated, 2)), BIGRAM_VOCAB, alpha),
    )


def support_rate(sequence: list[str], n: int, support: set[tuple[str, ...]]) -> float | None:
    grams = ngrams(sequence, n)
    if not grams:
        return None
    return sum(gram in support for gram in grams) / len(grams)


def transition_distance(expert: list[str], generated: list[str], alpha: float) -> float | None:
    expert_rows: dict[str, Counter[str]] = {action: Counter() for action in ACTION_VOCAB}
    generated_rows: dict[str, Counter[str]] = {action: Counter() for action in ACTION_VOCAB}
    for source, target in zip(expert, expert[1:]):
        expert_rows[source][target] += 1
    for source, target in zip(generated, generated[1:]):
        generated_rows[source][target] += 1
    row_totals = {source: sum(row.values()) for source, row in expert_rows.items()}
    total = sum(row_totals.values())
    if total == 0:
        return None
    distance = 0.0
    for source, row_total in row_totals.items():
        if row_total == 0:
            continue
        p = probability_vector(expert_rows[source], ACTION_VOCAB, alpha)
        q = probability_vector(generated_rows[source], ACTION_VOCAB, alpha)
        distance += (row_total / total) * js_divergence(p, q)
    return distance


def load_expert_sequences(directory: Path) -> dict[str, list[str]]:
    sequences: dict[str, list[str]] = {}
    for path in sorted(directory.glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"{path}: expected a JSON list")
        actions = [canonical_action(record["action"][0]) for record in records if record.get("action")]
        if not actions:
            continue
        lesson_id = str(records[0].get("lesson_id", path.stem)).split("_")[0]
        if lesson_id in sequences:
            raise ValueError(f"{directory}: duplicate lesson_id {lesson_id}")
        sequences[lesson_id] = actions
    if not sequences:
        raise RuntimeError(f"no expert sequences found in {directory}")
    return sequences


def parse_run_label(label: str) -> tuple[str, int]:
    if "@" not in label:
        raise ValueError(f"source label must be SYSTEM@SEED, got {label!r}")
    system, raw_seed = label.rsplit("@", 1)
    if not system:
        raise ValueError(f"empty system in {label!r}")
    return system, int(raw_seed)


def parse_sources(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--source must be LABEL=PATH, got {value!r}")
        label, raw_path = value.split("=", 1)
        parse_run_label(label)
        if label in result:
            raise ValueError(f"duplicate source label: {label}")
        result[label] = Path(raw_path)
    if not result:
        raise ValueError("at least one --source is required")
    return result


def finite_mean(values: Iterable[float | None]) -> float | None:
    usable = [float(value) for value in values if value is not None]
    return mean(usable) if usable else None


def pooled_bigram_js(
    expert_by_lesson: dict[str, list[str]], generated_by_lesson: dict[str, list[str]], alpha: float
) -> float | None:
    expert_counts: Counter[tuple[str, str]] = Counter()
    generated_counts: Counter[tuple[str, str]] = Counter()
    for lesson_id in sorted(generated_by_lesson):
        expert_counts.update(ngrams(expert_by_lesson[lesson_id], 2))
        generated_counts.update(ngrams(generated_by_lesson[lesson_id], 2))
    if not expert_counts or not generated_counts:
        return None
    return js_divergence(
        probability_vector(expert_counts, BIGRAM_VOCAB, alpha),
        probability_vector(generated_counts, BIGRAM_VOCAB, alpha),
    )


def metric_rows_for_run(
    label: str,
    generated: dict[str, list[str]],
    expert_eval: dict[str, list[str]],
    train_support2: set[tuple[str, ...]],
    train_support3: set[tuple[str, ...]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    system, seed = parse_run_label(label)
    shared = sorted(set(generated) & set(expert_eval))
    if set(generated) != set(expert_eval):
        missing = sorted(set(expert_eval) - set(shared))
        extra = sorted(set(generated) - set(expert_eval))
        raise ValueError(f"{label}: held-out lesson mismatch; missing={missing}, extra={extra}")
    rows: list[dict[str, Any]] = []
    for lesson_id in shared:
        expert = expert_eval[lesson_id]
        sequence = generated[lesson_id]
        rows.append(
            {
                "system": system,
                "seed": seed,
                "run": label,
                "lesson_id": lesson_id,
                "expert_length": len(expert),
                "generated_length": len(sequence),
                "bigram_js": bigram_js(expert, sequence, PRIMARY_ALPHA),
                "transition_js": transition_distance(expert, sequence, PRIMARY_ALPHA),
                "bigram_support": support_rate(sequence, 2, train_support2),
                "trigram_support": support_rate(sequence, 3, train_support3),
            }
        )
    aggregate = {
        "system": system,
        "seed": seed,
        "run": label,
        "lesson_count": len(rows),
        "valid_bigram_lessons": sum(row["bigram_js"] is not None for row in rows),
        "paired_lesson_bigram_js_mean": finite_mean(row["bigram_js"] for row in rows),
        "paired_lesson_bigram_js_std": pstdev(
            [row["bigram_js"] for row in rows if row["bigram_js"] is not None]
        ) if sum(row["bigram_js"] is not None for row in rows) > 1 else 0.0,
        "pooled_bigram_js": pooled_bigram_js(expert_eval, generated, PRIMARY_ALPHA),
        "transition_js_mean": finite_mean(row["transition_js"] for row in rows),
        "bigram_support_mean": finite_mean(row["bigram_support"] for row in rows),
        "trigram_support_mean": finite_mean(row["trigram_support"] for row in rows),
    }
    return rows, aggregate


def system_lesson_values(rows: list[dict[str, Any]], metric: str) -> dict[str, dict[str, float]]:
    collected: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        value = row.get(metric)
        if value is None:
            continue
        collected.setdefault(row["system"], {}).setdefault(row["lesson_id"], []).append(float(value))
    return {
        system: {lesson: mean(values) for lesson, values in lessons.items()}
        for system, lessons in collected.items()
    }


def two_sided_p(draws: list[float]) -> float:
    if not draws:
        return 1.0
    # Add-one correction prevents impossible Monte-Carlo p=0 reports.
    nonpositive = (1 + sum(value <= 0 for value in draws)) / (len(draws) + 1)
    nonnegative = (1 + sum(value >= 0 for value in draws)) / (len(draws) + 1)
    return min(1.0, 2.0 * min(nonpositive, nonnegative))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def apply_holm(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda row: row["p_value"])
    running = 0.0
    count = len(ordered)
    for rank, row in enumerate(ordered):
        adjusted = min(1.0, (count - rank) * row["p_value"])
        running = max(running, adjusted)
        row["p_value_holm"] = running


def paired_bootstrap(
    lesson_rows: list[dict[str, Any]], reference: str, samples: int, seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    output: list[dict[str, Any]] = []
    for metric, direction in (("bigram_js", "lower"), ("transition_js", "lower"),
                              ("bigram_support", "higher"), ("trigram_support", "higher")):
        values = system_lesson_values(lesson_rows, metric)
        if reference not in values:
            continue
        for system in sorted(values):
            if system == reference:
                continue
            shared = sorted(set(values[reference]) & set(values[system]))
            if not shared:
                continue
            differences = [values[system][lesson] - values[reference][lesson] for lesson in shared]
            draws = [mean(rng.choice(differences) for _ in differences) for _ in range(samples)]
            output.append(
                {
                    "metric": metric,
                    "direction": direction,
                    "system": system,
                    "reference": reference,
                    "lesson_count": len(shared),
                    "difference": mean(differences),
                    "ci95_low": percentile(draws, 0.025),
                    "ci95_high": percentile(draws, 0.975),
                    "p_value": two_sided_p(draws),
                }
            )
    for metric in {row["metric"] for row in output}:
        apply_holm([row for row in output if row["metric"] == metric])
    return output


def summarize_systems(aggregates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    systems = sorted({row["system"] for row in aggregates})
    metrics = (
        "paired_lesson_bigram_js_mean", "pooled_bigram_js", "transition_js_mean",
        "bigram_support_mean", "trigram_support_mean",
    )
    for system in systems:
        runs = [row for row in aggregates if row["system"] == system]
        item: dict[str, Any] = {
            "system": system,
            "seed_count": len(runs),
            "lesson_count_per_seed": min(row["lesson_count"] for row in runs),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in runs if row.get(metric) is not None]
            item[f"{metric}_mean"] = mean(values) if values else None
            item[f"{metric}_std"] = pstdev(values) if len(values) > 1 else 0.0 if values else None
        output.append(item)
    return output


def sensitivity_rows(
    sources: dict[str, dict[str, list[str]]], expert_eval: dict[str, list[str]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, generated in sources.items():
        system, seed = parse_run_label(label)
        for alpha in SENSITIVITY_ALPHAS:
            lesson_values = [
                bigram_js(expert_eval[lesson], generated[lesson], alpha)
                for lesson in sorted(expert_eval)
            ]
            rows.append(
                {
                    "system": system,
                    "seed": seed,
                    "alpha": alpha,
                    "paired_lesson_bigram_js_mean": finite_mean(lesson_values),
                    "pooled_bigram_js": pooled_bigram_js(expert_eval, generated, alpha),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def unit_tests() -> list[str]:
    passed: list[str] = []
    assert abs(js_divergence([0.5, 0.5], [0.5, 0.5])) < 1e-12
    passed.append("P=Q implies JSD=0")
    assert abs(js_divergence([1.0, 0.0], [0.0, 1.0]) - 1.0) < 1e-12
    passed.append("disjoint point masses have base-2 JSD=1")
    assert support_rate(["a", "b"], 2, {("a", "b")}) == 1.0
    assert support_rate(["a", "b"], 2, set()) == 0.0
    passed.append("expert support boundary cases pass")
    a, b = ACTION_VOCAB[:2]
    assert abs(transition_distance([a, b, a], [a, b, a], 0.5) or 0.0) < 1e-12
    passed.append("identical transition matrices have distance=0")
    assert bigram_js(["a"], ["a"], 0.5) is None
    passed.append("length<2 lesson bigram metric is NA")
    p = probability_vector(Counter({("a", "a"): 1}), (("a", "a"), ("a", "b")), 0.5)
    assert abs(sum(p) - 1.0) < 1e-12 and all(value > 0 for value in p)
    passed.append("Jeffreys smoothing is normalized and positive")
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-train-dir", type=Path, required=True)
    parser.add_argument("--expert-eval-dir", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[], metavar="SYSTEM@SEED=PATH")
    parser.add_argument("--reference-system", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/g2"))
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be >=100")

    source_paths = parse_sources(args.source)
    expert_train = load_expert_sequences(args.expert_train_dir)
    expert_eval = load_expert_sequences(args.expert_eval_dir)
    overlap = sorted(set(expert_train) & set(expert_eval))
    if overlap:
        raise ValueError(f"train/eval lesson leakage: {overlap}")

    train_support2 = {gram for seq in expert_train.values() for gram in ngrams(seq, 2)}
    train_support3 = {gram for seq in expert_train.values() for gram in ngrams(seq, 3)}
    loaded_sources: dict[str, dict[str, list[str]]] = {}
    source_metadata: dict[str, Any] = {}
    lesson_rows: list[dict[str, Any]] = []
    run_aggregates: list[dict[str, Any]] = []
    for label, path in source_paths.items():
        sequences, metadata = load_trajectory_dir(path)
        loaded_sources[label] = sequences
        source_metadata[label] = metadata
        rows, aggregate = metric_rows_for_run(
            label, sequences, expert_eval, train_support2, train_support3
        )
        lesson_rows.extend(rows)
        run_aggregates.append(aggregate)

    systems = sorted({parse_run_label(label)[0] for label in source_paths})
    reference = args.reference_system
    if reference is None:
        reference = "sft_bc" if "sft_bc" in systems else systems[0]
    if reference not in systems:
        raise ValueError(f"reference system {reference!r} not in sources")
    comparisons = paired_bootstrap(
        lesson_rows, reference, args.bootstrap_samples, args.bootstrap_seed
    )
    system_rows = summarize_systems(run_aggregates)
    sensitivity = sensitivity_rows(loaded_sources, expert_eval)
    report = unit_tests()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "lesson_metrics.csv", lesson_rows)
    write_csv(args.output_dir / "run_aggregate_metrics.csv", run_aggregates)
    write_csv(args.output_dir / "paper_baseline_table.csv", system_rows)
    write_csv(args.output_dir / "bootstrap_results.csv", comparisons)
    write_csv(args.output_dir / "smoothing_sensitivity.csv", sensitivity)
    (args.output_dir / "aggregate_metrics.json").write_text(
        json.dumps({"systems": system_rows, "runs": run_aggregates}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    reference_object = {
        "metric_version": METRIC_VERSION,
        "action_vocab": ACTION_VOCAB,
        "bigram_vocab_size": len(BIGRAM_VOCAB),
        "train_lesson_count": len(expert_train),
        "eval_lesson_count": len(expert_eval),
        "train_bigram_support_size": len(train_support2),
        "train_trigram_support_size": len(train_support3),
        "train_hash": file_sha256(args.expert_train_dir.glob("*.json")),
        "eval_hash": file_sha256(args.expert_eval_dir.glob("*.json")),
    }
    (args.output_dir / "expert_reference.json").write_text(
        json.dumps(reference_object, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config = {
        **reference_object,
        "primary_endpoint": "paired_lesson_bigram_js_mean",
        "primary_alpha": PRIMARY_ALPHA,
        "sensitivity_alphas": SENSITIVITY_ALPHAS,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_unit": "lesson; model seeds averaged within lesson",
        "multiple_comparison_correction": "Holm within metric family",
        "reference_system": reference,
        "sources": {label: str(path) for label, path in source_paths.items()},
        "source_metadata": source_metadata,
        "git_commit": git_commit(),
        "next_action_macro_f1": "not computed: rollout files do not contain paired expert-state predictions",
    }
    (args.output_dir / "metric_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "unit_test_report.txt").write_text(
        "\n".join(f"PASS: {item}" for item in report) + "\n", encoding="utf-8"
    )
    best = min(system_rows, key=lambda row: row["paired_lesson_bigram_js_mean_mean"])
    analysis = [
        "# G2 ACL-style baseline evaluation",
        "",
        f"- Primary endpoint: paired lesson bigram JSD (base 2, alpha={PRIMARY_ALPHA}; lower is better).",
        f"- Best observed system on the primary endpoint: `{best['system']}` "
        f"({best['paired_lesson_bigram_js_mean_mean']:.6f}).",
        f"- Inference is paired by held-out lesson with {args.bootstrap_samples:,} cluster-bootstrap draws; "
        "model seeds are averaged within each lesson and Holm correction is applied within metric family.",
        "- Expert n-gram support is built only from the frozen training split.",
        "- Smoothing sensitivity changes the absolute JSD scale substantially; system rankings and effect "
        "directions must therefore be checked in `smoothing_sensitivity.csv`.",
        "- Next-action Macro-F1 is intentionally not reported because free-running trajectories are not "
        "paired predictions on expert states.",
        "- Statistical baselines are diagnostic controls, not substitutes for state-conditioned learned policies.",
        "",
    ]
    (args.output_dir / "analysis.md").write_text("\n".join(analysis), encoding="utf-8")
    latex_lines = [
        "% Auto-generated G2 baseline table.",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "System & Paired JS $\\downarrow$ & Pooled JS $\\downarrow$ & Transition JS $\\downarrow$ & Bigram support $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for row in sorted(system_rows, key=lambda item: item["paired_lesson_bigram_js_mean_mean"]):
        name = row["system"].replace("_", "\\_")
        latex_lines.append(
            f"{name} & {row['paired_lesson_bigram_js_mean_mean']:.4f} $\\pm$ {row['paired_lesson_bigram_js_mean_std']:.4f} "
            f"& {row['pooled_bigram_js_mean']:.4f} $\\pm$ {row['pooled_bigram_js_std']:.4f} "
            f"& {row['transition_js_mean_mean']:.4f} $\\pm$ {row['transition_js_mean_std']:.4f} "
            f"& {row['bigram_support_mean_mean']:.4f} $\\pm$ {row['bigram_support_mean_std']:.4f} \\\\"
        )
    latex_lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    (args.output_dir / "paper_baseline_table.tex").write_text(
        "\n".join(latex_lines), encoding="utf-8"
    )

    print(f"G2 complete: {len(systems)} systems, {len(run_aggregates)} runs, {len(expert_eval)} lessons")
    for row in sorted(system_rows, key=lambda item: item["paired_lesson_bigram_js_mean_mean"]):
        print(f"{row['system']}: paired bigram JSD={row['paired_lesson_bigram_js_mean_mean']:.6f}")
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
