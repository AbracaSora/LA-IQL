"""G3 rationale--action consistency evaluation.

The frozen automatic endpoint is incremental simulatability:
Macro-F1(state+rationale -> selected action) minus Macro-F1(state -> selected
action).  Predictors are trained only on the expert training split.  Evaluation
also masks action-label leakage and reports 20 within-lesson/role shuffles.

Baseline trajectories without a non-empty rationale are audited and excluded;
they are never assigned a synthetic G3 score.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from iqlearning.actions import END_INDEX, SYMBOL_NAMES, SYMBOLS, action_to_index
from iqlearning.text_eval import (
    FixedLabelNB,
    accuracy,
    char_ngrams,
    confusion_matrix,
    macro_f1,
    normalize_text,
    per_class_f1,
    state_text,
    supported_macro_f1,
)
from scripts.evaluation.evaluate_g1 import file_sha256, git_commit

METRIC_VERSION = "g3-v1"
ACTION_COUNT = 31
SHUFFLE_SEEDS = tuple(range(2026080700, 2026080720))


def action_lexicon() -> list[str]:
    values = {"END", "结束对话", *SYMBOLS, *SYMBOL_NAMES.values()}
    for role in ("学生", "老师"):
        for symbol in SYMBOLS:
            values.add(f"{role}:{symbol}")
            values.add(f"{role}：{symbol}")
            values.add(f"{role}:{SYMBOL_NAMES[symbol]}")
            values.add(f"{role}：{SYMBOL_NAMES[symbol]}")
    return sorted(values, key=lambda value: (-len(value), value.casefold()))


FROZEN_LEXICON = action_lexicon()
LEAKAGE_PATTERN = re.compile("|".join(re.escape(value) for value in FROZEN_LEXICON), re.IGNORECASE)
SCHEMA_PATTERN = re.compile(r"<\s*(?:action|selected_action)\s*>.*?<\s*/\s*(?:action|selected_action)\s*>", re.I | re.S)


def mask_rationale(text: object) -> tuple[str, list[str]]:
    raw = str(text or "")
    matches: list[str] = []
    raw = SCHEMA_PATTERN.sub(lambda match: matches.append(match.group(0)) or "[MASK_ACTION]", raw)
    masked = LEAKAGE_PATTERN.sub(lambda match: matches.append(match.group(0)) or "[MASK_ACTION]", raw)
    return masked, matches


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value or "@" not in value.split("=", 1)[0]:
        raise ValueError(f"--source must be SYSTEM@SEED=PATH, got {value!r}")
    label, raw_path = value.split("=", 1)
    return label, Path(raw_path)


def trajectory_rationale(trajectory: dict[str, Any], index: int, record: dict[str, Any]) -> str:
    value = record.get("rationale")
    if value is None:
        values = trajectory.get("rationales")
        if isinstance(values, list) and index < len(values):
            value = values[index]
    return str(value or "").strip()


def load_eval_lesson_ids(directory: Path) -> set[str]:
    ids: set[str] = set()
    for path in sorted(directory.glob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if rows:
            ids.add(str(rows[0].get("lesson_id", path.stem)).split("_")[0])
    if not ids:
        raise RuntimeError(f"no evaluation lessons in {directory}")
    return ids


def audit_source(label: str, directory: Path, expected_lessons: set[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    reasons: Counter[str] = Counter()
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
        for index, turn in enumerate(turns):
            try:
                action = action_to_index(turn.get("selected_action"))
            except (TypeError, ValueError):
                reasons["invalid_selected_action"] += 1
                continue
            if action == END_INDEX:
                continue
            rationale = trajectory_rationale(trajectory, index, turn)
            if not isinstance(turn.get("state"), dict):
                reasons["missing_state"] += 1
            if not rationale:
                reasons["missing_rationale"] += 1
            if isinstance(turn.get("state"), dict) and rationale:
                masked, matches = mask_rationale(rationale)
                records.append({
                    "run": label,
                    "system": expected_system,
                    "seed": expected_seed,
                    "lesson_id": lesson,
                    "turn_id": int(turn.get("turn_id", index + 1)),
                    "role": turn["selected_action"][0],
                    "action": action,
                    "state": state_text(turn["state"]),
                    "rationale_raw": rationale,
                    "rationale_masked": masked,
                    "leakage_matches": matches,
                })
    missing_lessons = sorted(expected_lessons - lessons)
    extra_lessons = sorted(lessons - expected_lessons)
    if missing_lessons:
        reasons["heldout_lessons_missing"] += len(missing_lessons)
    if extra_lessons:
        reasons["heldout_lessons_extra"] += len(extra_lessons)
    eligible = not reasons and lessons == expected_lessons and bool(records)
    row = {
        "run": label,
        "path": str(directory),
        "eligible": eligible,
        "file_count": len(files),
        "lesson_count": len(lessons),
        "usable_turns": len(records),
        "expected_lesson_count": len(expected_lessons),
        "reasons": "|".join(f"{key}:{reasons[key]}" for key in sorted(reasons)),
    }
    return row, records if eligible else []


def discover_sources(roots: Iterable[Path]) -> list[tuple[str, Path]]:
    discovered: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.glob("**/seed*")):
            if not path.is_dir() or not any(path.glob("*.json")) or path.resolve() in seen:
                continue
            sample = json.loads(next(iter(sorted(path.glob("*.json")))).read_text(encoding="utf-8"))
            system = str(sample.get("system_id", path.parent.name))
            seed = int(sample.get("generation_seed", path.name.removeprefix("seed") or 0))
            discovered.append((f"{system}@{seed}", path))
            seen.add(path.resolve())
    return discovered


def load_expert_training(directory: Path) -> tuple[list[str], list[str], list[int], set[str]]:
    states: list[str] = []
    rationales: list[str] = []
    labels: list[int] = []
    lessons: set[str] = set()
    for path in sorted(directory.glob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            rationale = str(row.get("explanation") or "").strip()
            if not rationale or not isinstance(row.get("state"), dict) or not row.get("action"):
                continue
            label = action_to_index(row["action"][0])
            if label == END_INDEX:
                continue
            masked, _ = mask_rationale(rationale)
            states.append(state_text(row["state"]))
            rationales.append(masked)
            labels.append(label)
            lessons.add(str(row.get("lesson_id", path.stem)).split("_")[0])
    if not labels:
        raise RuntimeError(f"no usable predictor training rows in {directory}")
    return states, rationales, labels, lessons


def evaluate_run(records: list[dict[str, Any]], models: dict[str, FixedLabelNB]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    truth = [row["action"] for row in records]
    state_inputs = [row["state"] for row in records]
    rationale_inputs = [row["rationale_masked"] for row in records]
    combined_inputs = [f"{s}\n[RATIONALE]\n{r}" for s, r in zip(state_inputs, rationale_inputs)]
    predictions = {
        "state": models["state"].predict(state_inputs),
        "rationale": models["rationale"].predict(rationale_inputs),
        "combined": models["combined"].predict(combined_inputs),
    }
    f1 = {key: macro_f1(truth, value, ACTION_COUNT) for key, value in predictions.items()}
    lesson_rows: list[dict[str, Any]] = []
    for lesson in sorted({row["lesson_id"] for row in records}):
        indices = [index for index, row in enumerate(records) if row["lesson_id"] == lesson]
        lesson_truth = [truth[index] for index in indices]
        f_state = macro_f1(lesson_truth, [predictions["state"][index] for index in indices], ACTION_COUNT)
        f_combined = macro_f1(lesson_truth, [predictions["combined"][index] for index in indices], ACTION_COUNT)
        lesson_rows.append({"lesson_id": lesson, "turns": len(indices), "state_macro_f1_31": f_state,
                            "combined_macro_f1_31": f_combined, "delta_sim": f_combined - f_state})
    majority = Counter(models["training_labels"]).most_common(1)[0][0]  # type: ignore[arg-type]
    aggregate = {
        "turn_count": len(records),
        "lesson_count": len(lesson_rows),
        "state_macro_f1_31": f1["state"],
        "rationale_macro_f1_31": f1["rationale"],
        "combined_macro_f1_31": f1["combined"],
        "delta_sim": f1["combined"] - f1["state"],
        "combined_supported_macro_f1": supported_macro_f1(truth, predictions["combined"], ACTION_COUNT),
        "combined_accuracy": accuracy(truth, predictions["combined"]),
        "majority_macro_f1_31": macro_f1(truth, [majority] * len(truth), ACTION_COUNT),
    }
    matrices = {key: confusion_matrix(truth, value, ACTION_COUNT) for key, value in predictions.items()}
    return aggregate, lesson_rows, matrices


def shuffled_controls(records: list[dict[str, Any]], models: dict[str, FixedLabelNB]) -> list[dict[str, Any]]:
    truth = [row["action"] for row in records]
    state_inputs = [row["state"] for row in records]
    state_f1 = macro_f1(truth, models["state"].predict(state_inputs), ACTION_COUNT)
    groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(records):
        groups.setdefault((row["lesson_id"], row["role"]), []).append(index)
    output: list[dict[str, Any]] = []
    combined_model = models["combined"]
    separator = normalize_text("\n[RATIONALE]\n")
    separator_scores = combined_model.feature_log_scores(char_ngrams(separator))
    priors = combined_model.prior_log_scores()
    state_parts = [normalize_text(row["state"]) for row in records]
    rationale_parts = [normalize_text(row["rationale_masked"]) for row in records]
    state_scores = [combined_model.feature_log_scores(char_ngrams(value)) for value in state_parts]
    rationale_scores = [combined_model.feature_log_scores(char_ngrams(value)) for value in rationale_parts]

    def boundary_features(left: str, right: str) -> Counter[str]:
        features: Counter[str] = Counter()
        for n in (2, 3):
            for left_size in range(1, n):
                right_size = n - left_size
                if len(left) >= left_size and len(right) >= right_size:
                    features[left[-left_size:] + right[:right_size]] += 1
        return features

    state_boundary_scores = [
        combined_model.feature_log_scores(boundary_features(value, separator)) for value in state_parts
    ]
    rationale_boundary_scores = [
        combined_model.feature_log_scores(boundary_features(separator, value)) for value in rationale_parts
    ]
    for seed in SHUFFLE_SEEDS:
        rng = random.Random(seed)
        shuffled_indices = list(range(len(records)))
        for indices in groups.values():
            values = [shuffled_indices[index] for index in indices]
            rng.shuffle(values)
            for index, value in zip(indices, values):
                shuffled_indices[index] = value
        predictions: list[int] = []
        for state_index, rationale_index in enumerate(shuffled_indices):
            values = [
                priors[label]
                + state_scores[state_index][label]
                + state_boundary_scores[state_index][label]
                + separator_scores[label]
                + rationale_boundary_scores[rationale_index][label]
                + rationale_scores[rationale_index][label]
                for label in range(ACTION_COUNT)
            ]
            predictions.append(max(range(ACTION_COUNT), key=lambda label: (values[label], -label)))
        score = macro_f1(truth, predictions, ACTION_COUNT)
        output.append({"shuffle_seed": seed, "shuffled_combined_macro_f1_31": score,
                       "delta_shuffle": score - state_f1})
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


def unit_tests() -> list[str]:
    report: list[str] = []
    masked, matches = mask_rationale("建议老师:Ipk，也就是基础知识类提问")
    assert "Ipk" not in masked and "基础知识类提问" not in masked and len(matches) >= 2
    report.append("PASS action symbols and names are masked")
    model = FixedLabelNB(3).fit(["甲甲", "乙乙", "丙丙"], [0, 1, 2])
    assert model.predict_one("甲甲") == 0
    report.append("PASS deterministic fixed-label classifier")
    assert macro_f1([0, 1, 2], [0, 1, 2], 3) == 1.0
    report.append("PASS fixed-label Macro-F1")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-train-dir", type=Path, required=True)
    parser.add_argument("--expert-eval-dir", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--candidate-root", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/g3"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    expected_lessons = load_eval_lesson_ids(args.expert_eval_dir)
    explicit = [parse_source(value) for value in args.source]
    sources = explicit + discover_sources(args.candidate_root)
    unique: dict[tuple[str, str], Path] = {}
    for label, path in sources:
        unique[(label, str(path.resolve()))] = path
    audits: list[dict[str, Any]] = []
    eligible: list[tuple[str, Path, list[dict[str, Any]]]] = []
    for label, raw_path in unique:
        path = unique[(label, raw_path)]
        audit, records = audit_source(label, path, expected_lessons)
        audits.append(audit)
        if audit["eligible"]:
            eligible.append((label, path, records))
    write_csv(args.output_dir / "eligibility_audit.csv", audits)

    train_states, train_rationales, train_labels, train_lessons = load_expert_training(args.expert_train_dir)
    overlap = train_lessons & expected_lessons
    if overlap:
        raise RuntimeError(f"predictor train/evaluation lesson overlap: {sorted(overlap)}")
    models: dict[str, Any] = {
        "state": FixedLabelNB(ACTION_COUNT).fit(train_states, train_labels),
        "rationale": FixedLabelNB(ACTION_COUNT).fit(train_rationales, train_labels),
        "combined": FixedLabelNB(ACTION_COUNT).fit(
            [f"{s}\n[RATIONALE]\n{r}" for s, r in zip(train_states, train_rationales)], train_labels
        ),
        "training_labels": train_labels,
    }
    score_rows: list[dict[str, Any]] = []
    all_lessons: list[dict[str, Any]] = []
    all_leakage: list[dict[str, Any]] = []
    all_shuffles: list[dict[str, Any]] = []
    matrices: dict[str, Any] = {}
    for label, _path, records in eligible:
        system, seed = label.rsplit("@", 1)
        aggregate, lessons, run_matrices = evaluate_run(records, models)
        score_rows.append({"metric_version": METRIC_VERSION, "system": system, "seed": int(seed), "run": label, **aggregate})
        all_lessons.extend({"metric_version": METRIC_VERSION, "system": system, "seed": int(seed), "run": label, **row} for row in lessons)
        for row in records:
            all_leakage.append({"metric_version": METRIC_VERSION, "run": label, "lesson_id": row["lesson_id"],
                                "turn_id": row["turn_id"], "leakage": bool(row["leakage_matches"]),
                                "match_count": len(row["leakage_matches"]),
                                "masked_empty": not row["rationale_masked"].replace("[MASK_ACTION]", "").strip()})
        all_shuffles.extend({"metric_version": METRIC_VERSION, "run": label, **row} for row in shuffled_controls(records, models))
        matrices[label] = run_matrices
    write_csv(args.output_dir / "predictor_scores.csv", score_rows)
    write_csv(args.output_dir / "lesson_metrics.csv", all_lessons)
    write_csv(args.output_dir / "leakage_audit.csv", all_leakage)
    write_csv(args.output_dir / "shuffle_controls.csv", all_shuffles)
    (args.output_dir / "confusion_matrices.json").write_text(json.dumps(matrices, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "leakage_lexicon.json").write_text(json.dumps(FROZEN_LEXICON, ensure_ascii=False, indent=2), encoding="utf-8")
    config = {
        "metric_version": METRIC_VERSION,
        "primary_endpoint": "delta_sim_masked_macro_f1_31",
        "predictor": "character_1_3gram_multinomial_nb",
        "predictor_train_lessons": sorted(train_lessons),
        "evaluation_lessons": sorted(expected_lessons),
        "shuffle_seeds": list(SHUFFLE_SEEDS),
        "sources_audited": [row["run"] for row in audits],
        "eligible_sources": [label for label, _, _ in eligible],
        "data_hash": file_sha256(sorted(args.expert_train_dir.glob("*.json")) + sorted(args.expert_eval_dir.glob("*.json"))),
        "trajectory_hash": file_sha256([p for _, path, _ in eligible for p in sorted(path.glob("*.json"))]) if eligible else None,
        "commit": git_commit(),
    }
    (args.output_dir / "metric_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    report = unit_tests()
    (args.output_dir / "unit_test_report.txt").write_text("\n".join(report + [f"{len(report)}/{len(report)} tests passed"]) + "\n", encoding="utf-8")
    print(f"G3 audited {len(audits)} sources; eligible={len(eligible)}; results={args.output_dir}")


if __name__ == "__main__":
    main()
