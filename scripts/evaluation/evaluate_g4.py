"""G4 classroom-context appropriateness evaluation.

This script implements the reproducible automatic layer: a frozen independent
31-way state+utterance action classifier, local lexical/exact redundancy, and
deterministic severe-format/role-conflict checks.  It also emits blinded items
and a frozen 1--5 rubric; human ratings remain the G4 primary endpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from iqlearning.actions import END_INDEX, action_to_index, index_to_action
from iqlearning.text_eval import (
    FixedLabelNB,
    accuracy,
    confusion_matrix,
    macro_f1,
    normalize_text,
    percentile,
    state_text,
    supported_macro_f1,
)
from scripts.evaluation.evaluate_g1 import file_sha256, git_commit

METRIC_VERSION = "g4-v1"
ACTION_COUNT = 31
BOOTSTRAP_SEED = 20260807
BOOTSTRAP_SAMPLES = 10_000
BLINDING_SEED = 20260808
SCHEMA_PATTERN = re.compile(r"<\s*/?\s*(?:action|rationale|selected_action)\b", re.I)
SPEAKER_PREFIX = re.compile(r"^\s*(?:老师|学生)\s*[：:]\s*")


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value or "@" not in value.split("=", 1)[0]:
        raise ValueError(f"--source must be SYSTEM@SEED=PATH, got {value!r}")
    label, raw_path = value.split("=", 1)
    return label, Path(raw_path)


def load_eval_lesson_ids(directory: Path) -> set[str]:
    ids: set[str] = set()
    for path in sorted(directory.glob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if rows:
            ids.add(str(rows[0].get("lesson_id", path.stem)).split("_")[0])
    if not ids:
        raise RuntimeError(f"no evaluation lessons in {directory}")
    return ids


def discover_sources(roots: Iterable[Path]) -> list[tuple[str, Path]]:
    output: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.glob("**/seed*")):
            files = sorted(path.glob("*.json")) if path.is_dir() else []
            if not files or path.resolve() in seen:
                continue
            sample = json.loads(files[0].read_text(encoding="utf-8"))
            system = str(sample.get("system_id", path.parent.name))
            seed = int(sample.get("generation_seed", path.name.removeprefix("seed") or 0))
            output.append((f"{system}@{seed}", path))
            seen.add(path.resolve())
    return output


def audit_source(label: str, directory: Path, expected_lessons: set[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    reasons: defaultdict[str, int] = defaultdict(int)
    records: list[dict[str, Any]] = []
    lessons: set[str] = set()
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    if not files:
        reasons["no_trajectory_json"] += 1
    expected_system, raw_seed = label.rsplit("@", 1)
    expected_seed = int(raw_seed)
    for path in files:
        trajectory = json.loads(path.read_text(encoding="utf-8"))
        lesson = str(trajectory.get("lesson_id", path.stem)).split("_")[0]
        lessons.add(lesson)
        if str(trajectory.get("system_id")) != expected_system:
            reasons["system_id_mismatch"] += 1
        if int(trajectory.get("generation_seed", -1)) != expected_seed:
            reasons["generation_seed_mismatch"] += 1
        turns = trajectory.get("turn_records")
        if not isinstance(turns, list):
            reasons["missing_turn_records"] += 1
            continue
        expected_turn = 1
        for turn in turns:
            if int(turn.get("turn_id", -1)) != expected_turn:
                reasons["invalid_turn_order"] += 1
            expected_turn += 1
            try:
                action = action_to_index(turn.get("selected_action"))
            except (TypeError, ValueError):
                reasons["invalid_selected_action"] += 1
                continue
            if action == END_INDEX:
                continue
            state = turn.get("state")
            utterance = str(turn.get("selected_utterance") or "").strip()
            if not isinstance(state, dict):
                reasons["missing_state"] += 1
            if not utterance:
                reasons["missing_selected_utterance"] += 1
            if isinstance(state, dict) and utterance:
                selected_action = turn["selected_action"]
                records.append({
                    "run": label,
                    "system": expected_system,
                    "seed": expected_seed,
                    "lesson_id": lesson,
                    "turn_id": int(turn.get("turn_id")),
                    "state_raw": state,
                    "state": state_text(state),
                    "selected_action": selected_action,
                    "action": action,
                    "role": selected_action[0],
                    "utterance": utterance,
                })
    missing = expected_lessons - lessons
    extra = lessons - expected_lessons
    if missing:
        reasons["heldout_lessons_missing"] += len(missing)
    if extra:
        reasons["heldout_lessons_extra"] += len(extra)
    eligible = not reasons and lessons == expected_lessons and bool(records)
    audit = {
        "run": label,
        "path": str(directory),
        "eligible": eligible,
        "file_count": len(files),
        "lesson_count": len(lessons),
        "usable_turns": len(records),
        "expected_lesson_count": len(expected_lessons),
        "reasons": "|".join(f"{key}:{reasons[key]}" for key in sorted(reasons)),
    }
    return audit, records if eligible else []


def expert_utterance(row: dict[str, Any]) -> str:
    next_state = row.get("next_state")
    current_state = row.get("state")
    if not isinstance(next_state, dict):
        return ""
    next_text = next_state.get("text")
    current_text = current_state.get("text", []) if isinstance(current_state, dict) else []
    if not isinstance(next_text, list) or not next_text:
        return ""
    if isinstance(current_text, list):
        # Usually the last next-state utterance is the realization of row.action.
        for value in reversed(next_text):
            if value not in current_text or value == next_text[-1]:
                return SPEAKER_PREFIX.sub("", str(value))
    return SPEAKER_PREFIX.sub("", str(next_text[-1]))


def classifier_input(state: dict[str, Any], utterance: str, utterance_weight: int) -> str:
    segment = f"[UTTERANCE]\n{SPEAKER_PREFIX.sub('', utterance)}"
    return f"{state_text(state)}\n" + "\n".join([segment] * utterance_weight)


def load_classifier_data(directory: Path) -> tuple[list[tuple[dict[str, Any], str]], list[int], set[str]]:
    examples: list[tuple[dict[str, Any], str]] = []
    labels: list[int] = []
    lessons: set[str] = set()
    for path in sorted(directory.glob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            lesson = str(row.get("lesson_id", path.stem)).split("_")[0]
            lessons.add(lesson)
            utterance = expert_utterance(row)
            if not utterance or not isinstance(row.get("state"), dict) or not row.get("action"):
                continue
            label = action_to_index(row["action"][0])
            if label == END_INDEX:
                continue
            examples.append((row["state"], utterance))
            labels.append(label)
    if not labels:
        raise RuntimeError(f"no classifier records in {directory}")
    return examples, labels, lessons


def train_classifier(
    train_directory: Path, validation_directory: Path, eval_lessons: set[str]
) -> tuple[FixedLabelNB, set[str], int, int, list[dict[str, Any]], int]:
    train_examples, train_labels, train_lessons = load_classifier_data(train_directory)
    validation_examples, validation_labels, validation_lessons = load_classifier_data(validation_directory)
    if train_lessons & validation_lessons:
        raise RuntimeError("classifier train/validation lessons overlap")
    if (train_lessons | validation_lessons) & eval_lessons:
        overlap = (train_lessons | validation_lessons) & eval_lessons
        raise RuntimeError(f"classifier development/evaluation lesson overlap: {sorted(overlap)}")
    candidates: list[tuple[tuple[float, float, int], FixedLabelNB, dict[str, Any]]] = []
    for weight in (1, 3, 6):
        model = FixedLabelNB(ACTION_COUNT).fit(
            [classifier_input(state, utterance, weight) for state, utterance in train_examples], train_labels
        )
        predictions = model.predict(
            classifier_input(state, utterance, weight) for state, utterance in validation_examples
        )
        row = {
            "utterance_weight": weight,
            "validation_macro_f1_31": macro_f1(validation_labels, predictions, ACTION_COUNT),
            "validation_supported_macro_f1": supported_macro_f1(validation_labels, predictions, ACTION_COUNT),
            "validation_accuracy": accuracy(validation_labels, predictions),
        }
        candidates.append(((row["validation_macro_f1_31"], row["validation_accuracy"], -weight), model, row))
    _, classifier, selected = max(candidates, key=lambda value: value[0])
    majority_label = max(set(train_labels), key=lambda label: (train_labels.count(label), -label))
    return classifier, train_lessons, len(train_labels), int(selected["utterance_weight"]), [row for _, _, row in candidates], majority_label


def audit_classifier(directory: Path, classifier: FixedLabelNB, utterance_weight: int, majority_label: int) -> dict[str, Any]:
    examples, labels, lessons = load_classifier_data(directory)
    texts = [classifier_input(state, utterance, utterance_weight) for state, utterance in examples]
    predictions = classifier.predict(texts)
    return {
        "split": "heldout_expert_eval",
        "lesson_count": len(lessons),
        "record_count": len(labels),
        "macro_f1_31": macro_f1(labels, predictions, ACTION_COUNT),
        "supported_macro_f1": supported_macro_f1(labels, predictions, ACTION_COUNT),
        "accuracy": accuracy(labels, predictions),
        "majority_macro_f1_31": macro_f1(labels, [majority_label] * len(labels), ACTION_COUNT),
        "majority_accuracy": accuracy(labels, [majority_label] * len(labels)),
    }


def trigrams(text: str) -> set[str]:
    value = normalize_text(text)
    return {value[index : index + 3] for index in range(max(0, len(value) - 2))}


def trigram_jaccard(first: str, second: str) -> float:
    a, b = trigrams(first), trigrams(second)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if a | b else 0.0


def role_conflict(role: str, utterance: str) -> bool:
    normalized = utterance.strip()
    if role == "老师" and normalized.startswith(("学生：", "学生:")):
        return True
    if role == "学生" and normalized.startswith(("老师：", "老师:")):
        return True
    return False


def evaluate_run(records: list[dict[str, Any]], classifier: FixedLabelNB, utterance_weight: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    ordered = sorted(records, key=lambda row: (row["lesson_id"], row["turn_id"]))
    inputs = [classifier_input(row["state_raw"], row["utterance"], utterance_weight) for row in ordered]
    probabilities = [classifier.probability_one(value) for value in inputs]
    predictions = [max(range(ACTION_COUNT), key=lambda label: (values[label], -label)) for values in probabilities]
    histories: dict[tuple[str, str], list[str]] = defaultdict(list)
    turn_rows: list[dict[str, Any]] = []
    for row, prediction, probs in zip(ordered, predictions, probabilities):
        key = (row["lesson_id"], row["role"])
        prior = histories[key][-3:]
        lexical = max((trigram_jaccard(row["utterance"], value) for value in prior), default=None)
        exact = normalize_text(row["utterance"]) in {normalize_text(value) for value in prior}
        schema = bool(SCHEMA_PATTERN.search(row["utterance"]))
        conflict = role_conflict(row["role"], row["utterance"])
        turn_rows.append({
            "lesson_id": row["lesson_id"], "turn_id": row["turn_id"], "role": row["role"],
            "selected_action_idx": row["action"], "predicted_action_idx": prediction,
            "selected_action_probability": probs[row["action"]], "consistent": prediction == row["action"],
            "local_trigram_redundancy": lexical, "exact_normalized_repetition": exact,
            "schema_leakage": schema, "role_conflict": conflict, "severe_violation": schema or conflict,
        })
        histories[key].append(row["utterance"])
    lesson_rows: list[dict[str, Any]] = []
    for lesson in sorted({row["lesson_id"] for row in turn_rows}):
        subset = [row for row in turn_rows if row["lesson_id"] == lesson]
        truth = [row["selected_action_idx"] for row in subset]
        pred = [row["predicted_action_idx"] for row in subset]
        lexical = [row["local_trigram_redundancy"] for row in subset if row["local_trigram_redundancy"] is not None]
        lesson_rows.append({
            "lesson_id": lesson, "turns": len(subset),
            "consistency_macro_f1_31": macro_f1(truth, pred, ACTION_COUNT),
            "consistency_supported_macro_f1": supported_macro_f1(truth, pred, ACTION_COUNT),
            "consistency_accuracy": accuracy(truth, pred),
            "selected_action_probability_mean": mean(row["selected_action_probability"] for row in subset),
            "local_trigram_redundancy_mean": mean(lexical) if lexical else None,
            "exact_repetition_rate": mean(float(row["exact_normalized_repetition"]) for row in subset),
            "severe_violation_rate": mean(float(row["severe_violation"]) for row in subset),
        })
    truth = [row["selected_action_idx"] for row in turn_rows]
    pred = [row["predicted_action_idx"] for row in turn_rows]
    lexical = [row["local_trigram_redundancy"] for row in turn_rows if row["local_trigram_redundancy"] is not None]
    aggregate = {
        "lesson_count": len(lesson_rows), "turn_count": len(turn_rows),
        "consistency_macro_f1_31": macro_f1(truth, pred, ACTION_COUNT),
        "consistency_supported_macro_f1": supported_macro_f1(truth, pred, ACTION_COUNT),
        "consistency_accuracy": accuracy(truth, pred),
        "selected_action_probability_mean": mean(row["selected_action_probability"] for row in turn_rows),
        "local_trigram_redundancy_mean": mean(lexical) if lexical else None,
        "exact_repetition_rate": mean(float(row["exact_normalized_repetition"]) for row in turn_rows),
        "severe_violation_rate": mean(float(row["severe_violation"]) for row in turn_rows),
        "confusion_matrix": confusion_matrix(truth, pred, ACTION_COUNT),
    }
    return turn_rows, lesson_rows, aggregate


def system_table(run_rows: list[dict[str, Any]], lesson_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = ["consistency_macro_f1_31", "consistency_supported_macro_f1", "consistency_accuracy",
               "selected_action_probability_mean", "local_trigram_redundancy_mean",
               "exact_repetition_rate", "severe_violation_rate"]
    output: list[dict[str, Any]] = []
    for system in sorted({row["system"] for row in run_rows}):
        subset = [row for row in run_rows if row["system"] == system]
        lesson_subset = [row for row in lesson_rows if row["system"] == system]
        result: dict[str, Any] = {"metric_version": METRIC_VERSION, "system": system,
                                  "seeds": "|".join(str(row["seed"]) for row in sorted(subset, key=lambda x: x["seed"])),
                                  "seed_count": len(subset), "lesson_count_per_seed": min(row["lesson_count"] for row in subset)}
        for metric in metrics:
            values = [float(row[metric]) for row in lesson_subset if row.get(metric) is not None]
            result[metric] = mean(values) if values else None
        output.append(result)
    return output


def paired_bootstrap(lesson_rows: list[dict[str, Any]], samples: int) -> list[dict[str, Any]]:
    metrics = ["consistency_macro_f1_31", "local_trigram_redundancy_mean", "exact_repetition_rate", "severe_violation_rate"]
    systems = sorted({row["system"] for row in lesson_rows})
    by_system: dict[str, dict[str, dict[str, float]]] = {}
    for system in systems:
        by_system[system] = {}
        lessons = sorted({row["lesson_id"] for row in lesson_rows if row["system"] == system})
        for lesson in lessons:
            subset = [row for row in lesson_rows if row["system"] == system and row["lesson_id"] == lesson]
            by_system[system][lesson] = {metric: mean(float(row[metric]) for row in subset if row.get(metric) is not None)
                                         for metric in metrics if any(row.get(metric) is not None for row in subset)}
    rng = random.Random(BOOTSTRAP_SEED)
    output: list[dict[str, Any]] = []
    for index, first in enumerate(systems):
        for second in systems[index + 1:]:
            lessons = sorted(set(by_system[first]) & set(by_system[second]))
            for metric in metrics:
                pairs = [(by_system[first][lesson][metric], by_system[second][lesson][metric]) for lesson in lessons
                         if metric in by_system[first][lesson] and metric in by_system[second][lesson]]
                if not pairs:
                    continue
                observed = mean(a - b for a, b in pairs)
                draws: list[float] = []
                for _ in range(samples):
                    selected = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
                    draws.append(mean(a - b for a, b in selected))
                output.append({"metric_version": METRIC_VERSION, "system_a": first, "system_b": second,
                               "metric": metric, "lessons": len(pairs), "mean_difference_a_minus_b": observed,
                               "ci95_low": percentile(draws, .025), "ci95_high": percentile(draws, .975),
                               "bootstrap_samples": samples})
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_blinded_items(output_dir: Path, eligible: list[tuple[str, Path, list[dict[str, Any]]]], per_run: int) -> None:
    rng = random.Random(BLINDING_SEED)
    items: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    counter = 1
    for label, _path, records in eligible:
        chosen = list(records)
        rng.shuffle(chosen)
        for row in chosen[: min(per_run, len(chosen))]:
            item_id = f"G4-{counter:05d}"
            counter += 1
            items.append({"item_id": item_id, "state": row["state_raw"], "selected_action": row["selected_action"],
                          "selected_utterance": row["utterance"]})
            manifest.append({"item_id": item_id, "run": label, "lesson_id": row["lesson_id"], "turn_id": row["turn_id"]})
    rng.shuffle(items)
    with (output_dir / "blinded_items.jsonl").open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    write_csv(output_dir / "randomization_manifest.csv", manifest)


RUBRIC = """# G4 blind classroom-appropriateness rubric

Primary question: Given the classroom state, speaking role, topic, and selected
interaction act, how appropriate is the utterance?

- 1: clearly conflicts with context, role, or action, or creates serious factual/classroom risk.
- 2: mostly inappropriate and needs substantial rewriting.
- 3: usable, but has a clear contextual, role, action, or content defect.
- 4: appropriate and substantive, with only a minor issue.
- 5: highly appropriate, accurately realizes the action, and advances the lesson.

Use at least two blind raters per item and triple-rate at least 20%. Aggregate
within lesson before comparing systems. Report agreement and paired
lesson-cluster bootstrap confidence intervals. Automatic scores are diagnostic
and must not replace this primary endpoint.
"""


def unit_tests() -> list[str]:
    report: list[str] = []
    assert trigram_jaccard("ABCDEF", "ABCDEF") == 1.0
    report.append("PASS identical trigram Jaccard")
    assert normalize_text(" 老 师：好！ ") == normalize_text("老师:好!")
    report.append("PASS NFKC repetition normalization")
    assert role_conflict("学生", "老师：请回答") and not role_conflict("老师", "老师：请回答")
    report.append("PASS explicit role-conflict rule")
    assert macro_f1([0, 1], [0, 1], ACTION_COUNT) == 2 / ACTION_COUNT
    report.append("PASS zero-support fixed-31 Macro-F1")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-train-dir", type=Path, required=True)
    parser.add_argument("--expert-validation-dir", type=Path, required=True)
    parser.add_argument("--expert-eval-dir", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--candidate-root", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/g4"))
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--blind-items-per-run", type=int, default=20)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    eval_lessons = load_eval_lesson_ids(args.expert_eval_dir)
    classifier, train_lessons, train_records, utterance_weight, validation_grid, majority_label = train_classifier(
        args.expert_train_dir, args.expert_validation_dir, eval_lessons
    )
    classifier_audit = audit_classifier(args.expert_eval_dir, classifier, utterance_weight, majority_label)
    sources = [parse_source(value) for value in args.source] + discover_sources(args.candidate_root)
    unique: dict[tuple[str, str], Path] = {(label, str(path.resolve())): path for label, path in sources}
    audits: list[dict[str, Any]] = []
    eligible: list[tuple[str, Path, list[dict[str, Any]]]] = []
    for label, raw_path in unique:
        path = unique[(label, raw_path)]
        audit, records = audit_source(label, path, eval_lessons)
        audits.append(audit)
        if audit["eligible"]:
            eligible.append((label, path, records))
    write_csv(args.output_dir / "eligibility_audit.csv", audits)
    write_csv(args.output_dir / "classifier_audit.csv", [{"metric_version": METRIC_VERSION, **classifier_audit}])

    turn_output: list[dict[str, Any]] = []
    lesson_output: list[dict[str, Any]] = []
    run_output: list[dict[str, Any]] = []
    matrices: dict[str, Any] = {}
    for label, _path, records in eligible:
        system, raw_seed = label.rsplit("@", 1)
        seed = int(raw_seed)
        turns, lessons, aggregate = evaluate_run(records, classifier, utterance_weight)
        turn_output.extend({"metric_version": METRIC_VERSION, "system": system, "seed": seed, "run": label, **row} for row in turns)
        lesson_output.extend({"metric_version": METRIC_VERSION, "system": system, "seed": seed, "run": label, **row} for row in lessons)
        matrices[label] = aggregate.pop("confusion_matrix")
        run_output.append({"metric_version": METRIC_VERSION, "system": system, "seed": seed, "run": label, **aggregate})
    write_csv(args.output_dir / "automatic_turn_metrics.csv", turn_output)
    write_csv(args.output_dir / "automatic_lesson_metrics.csv", lesson_output)
    write_csv(args.output_dir / "run_metrics.csv", run_output)
    write_csv(args.output_dir / "paper_baseline_table.csv", system_table(run_output, lesson_output))
    write_csv(args.output_dir / "paired_bootstrap.csv", paired_bootstrap(lesson_output, args.bootstrap_samples))
    (args.output_dir / "confusion_matrices.json").write_text(json.dumps(matrices, ensure_ascii=False, indent=2), encoding="utf-8")
    write_blinded_items(args.output_dir, eligible, args.blind_items_per_run)
    (args.output_dir / "judgment_rubric.md").write_text(RUBRIC, encoding="utf-8")
    config = {
        "metric_version": METRIC_VERSION,
        "primary_human_endpoint": "blind_classroom_appropriateness_1_to_5",
        "primary_automatic_endpoint": "action_utterance_consistency_macro_f1_31",
        "classifier": "character_1_3gram_multinomial_nb",
        "classifier_train_lessons": sorted(train_lessons),
        "classifier_train_records": train_records,
        "classifier_utterance_weight": utterance_weight,
        "classifier_validation_grid": validation_grid,
        "classifier_audit": classifier_audit,
        "evaluation_lessons": sorted(eval_lessons),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": args.bootstrap_samples,
        "sources_audited": [row["run"] for row in audits],
        "eligible_sources": [label for label, _, _ in eligible],
        "data_hash": file_sha256(sorted(args.expert_train_dir.glob("*.json")) + sorted(args.expert_eval_dir.glob("*.json"))),
        "trajectory_hash": file_sha256([p for _, path, _ in eligible for p in sorted(path.glob("*.json"))]) if eligible else None,
        "commit": git_commit(),
        "claim_limit": "automatic screening only until blind human ratings are completed",
    }
    (args.output_dir / "metric_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    report = unit_tests()
    (args.output_dir / "unit_test_report.txt").write_text("\n".join(report + [f"{len(report)}/{len(report)} tests passed"]) + "\n", encoding="utf-8")
    print(f"G4 audited {len(audits)} sources; eligible={len(eligible)}; results={args.output_dir}")


if __name__ == "__main__":
    main()
