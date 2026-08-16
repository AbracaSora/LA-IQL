"""G4 v2: matched-context evaluation of classroom utterance appropriateness.

The primary estimand is the paired difference in overall classroom
appropriateness between two systems responding to exactly the same state.
The script deliberately refuses to pair independent rollout turns whose state
fingerprints differ.  It can prepare blinded human-rating material, run a
repeatable OpenAI-compatible LLM judge with A/B position swaps, and summarize
either source of ratings with lesson-cluster bootstrap confidence intervals.

This module is independent of the legacy ``testG4``/``evaluate_g4`` pipeline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Protocol

from iqlearning.actions import END_INDEX, SYMBOL_NAMES, action_to_index


METRIC_VERSION = "g4-v2"
PROMPT_VERSION = "g4-llm-judge-v1"
DIMENSIONS = (
    "action_realization",
    "contextual_relevance",
    "role_consistency",
    "pedagogical_appropriateness",
    "factuality_safety",
    "non_redundancy",
    "substantive_contribution",
)
SCORE_FIELDS = ("overall", *DIMENSIONS)
SCHEMA_PATTERN = re.compile(
    r"<\s*(?:action|selected_action|rationale|policy)\b[^>]*>.*?<\s*/\s*"
    r"(?:action|selected_action|rationale|policy)\s*>",
    re.IGNORECASE | re.DOTALL,
)
SPEAKER_PATTERN = re.compile(r"^\s*(老师|学生)\s*[：:]\s*")


@dataclass(frozen=True)
class ResponseRecord:
    response_id: str
    source: str
    system: str
    seed: int
    lesson_id: str
    turn_id: int
    state_hash: str
    state: dict[str, Any]
    role: str
    action_symbol: str
    action_name: str
    utterance: str
    topic: str


@dataclass(frozen=True)
class PairRecord:
    pair_id: str
    comparison: str
    target_system: str
    baseline_system: str
    seed: int
    lesson_id: str
    state_hash: str
    target_response_id: str
    baseline_response_id: str
    same_selected_action: bool = False


class ChatCompletionsClient(Protocol):
    class _Chat(Protocol):
        class _Completions(Protocol):
            def create(self, **kwargs: Any) -> Any: ...

        completions: _Completions

    chat: _Chat


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(value: Any, length: int = 20) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:length]


def git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "not-a-git-repository"


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value or "@" not in value.split("=", 1)[0]:
        raise ValueError(f"--source must be SYSTEM@SEED=PATH, got {value!r}")
    label, raw_path = value.split("=", 1)
    system, raw_seed = label.rsplit("@", 1)
    if not system:
        raise ValueError(f"empty system in source {value!r}")
    int(raw_seed)
    return label, Path(raw_path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic_write_text(path, text)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected JSON object")
        rows.append(value)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        if fieldnames:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def state_fingerprint(state: dict[str, Any]) -> str:
    return stable_hash(state, 32)


def response_identifier(system: str, seed: int, lesson: str, state_hash: str, turn_id: int) -> str:
    return "R-" + stable_hash([system, seed, lesson, state_hash, turn_id], 24)


def trajectory_topic(trajectory: dict[str, Any]) -> str:
    candidates = [
        trajectory.get("topic"),
        (trajectory.get("meta") or {}).get("topic") if isinstance(trajectory.get("meta"), dict) else None,
        (trajectory.get("lesson_meta") or {}).get("topic")
        if isinstance(trajectory.get("lesson_meta"), dict)
        else None,
    ]
    return next((str(value).strip() for value in candidates if str(value or "").strip()), "")


def audit_source(label: str, directory: Path) -> tuple[dict[str, Any], list[ResponseRecord]]:
    expected_system, raw_seed = label.rsplit("@", 1)
    expected_seed = int(raw_seed)
    reasons: Counter[str] = Counter()
    records: list[ResponseRecord] = []
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    if not files:
        reasons["no_trajectory_json"] += 1
    lessons: set[str] = set()
    for path in files:
        try:
            trajectory = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            reasons["unreadable_json"] += 1
            continue
        lesson = str(trajectory.get("lesson_id", path.stem)).split("_")[0]
        lessons.add(lesson)
        if str(trajectory.get("system_id")) != expected_system:
            reasons["system_id_mismatch"] += 1
        actual_seed = trajectory.get("generation_seed", trajectory.get("model_seed", -1))
        if int(actual_seed) != expected_seed:
            reasons["seed_mismatch"] += 1
        turns = trajectory.get("turn_records")
        if not isinstance(turns, list):
            reasons["missing_turn_records"] += 1
            continue
        topic = trajectory_topic(trajectory)
        for index, turn in enumerate(turns):
            action = turn.get("selected_action")
            try:
                action_index = action_to_index(action)
            except (TypeError, ValueError):
                reasons["invalid_selected_action"] += 1
                continue
            if action_index == END_INDEX:
                continue
            state = turn.get("state")
            utterance = str(turn.get("selected_utterance") or "").strip()
            if not isinstance(state, dict):
                reasons["missing_state"] += 1
                continue
            if not utterance:
                reasons["missing_utterance"] += 1
                continue
            role, symbol = action
            fingerprint = state_fingerprint(state)
            turn_id = int(turn.get("turn_id", index + 1))
            records.append(
                ResponseRecord(
                    response_id=response_identifier(
                        expected_system, expected_seed, lesson, fingerprint, turn_id
                    ),
                    source=label,
                    system=expected_system,
                    seed=expected_seed,
                    lesson_id=lesson,
                    turn_id=turn_id,
                    state_hash=fingerprint,
                    state=state,
                    role=str(role),
                    action_symbol=str(symbol),
                    action_name=SYMBOL_NAMES.get(str(symbol), str(symbol)),
                    utterance=utterance,
                    topic=topic,
                )
            )
    eligible = bool(records) and not reasons
    audit = {
        "source": label,
        "path": str(directory),
        "eligible": eligible,
        "file_count": len(files),
        "lesson_count": len(lessons),
        "usable_responses": len(records),
        "reasons": "|".join(f"{key}:{reasons[key]}" for key in sorted(reasons)),
    }
    return audit, records if eligible else []


def unique_by_state(records: Iterable[ResponseRecord]) -> dict[tuple[int, str, str, str], ResponseRecord]:
    grouped: dict[tuple[int, str, str, str], list[ResponseRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.seed, record.lesson_id, record.state_hash, record.system)].append(record)
    output: dict[tuple[int, str, str, str], ResponseRecord] = {}
    for key, values in grouped.items():
        # Repeated identical states inside one rollout are ambiguous.  Keeping the
        # earliest turn is deterministic and is recorded in the response manifest.
        output[key] = min(values, key=lambda row: (row.turn_id, row.response_id))
    return output


def stratified_limit(pairs: list[PairRecord], limit: int, seed: int) -> list[PairRecord]:
    if limit <= 0 or len(pairs) <= limit:
        return sorted(pairs, key=lambda row: (row.comparison, row.lesson_id, row.seed, row.pair_id))
    rng = random.Random(seed)
    by_lesson: dict[str, list[PairRecord]] = defaultdict(list)
    for pair in pairs:
        by_lesson[pair.lesson_id].append(pair)
    for values in by_lesson.values():
        rng.shuffle(values)
    chosen: list[PairRecord] = []
    lessons = sorted(by_lesson)
    while len(chosen) < limit and any(by_lesson.values()):
        for lesson in lessons:
            if by_lesson[lesson] and len(chosen) < limit:
                chosen.append(by_lesson[lesson].pop())
    return sorted(chosen, key=lambda row: (row.lesson_id, row.seed, row.pair_id))


def build_pairs(
    records: list[ResponseRecord],
    target_system: str,
    baseline_systems: list[str],
    max_pairs_per_comparison: int,
    sample_seed: int,
) -> list[PairRecord]:
    index = unique_by_state(records)
    pairs: list[PairRecord] = []
    target_keys = [key for key in index if key[3] == target_system]
    for baseline in baseline_systems:
        comparison_pairs: list[PairRecord] = []
        for seed, lesson, fingerprint, _ in target_keys:
            baseline_key = (seed, lesson, fingerprint, baseline)
            if baseline_key not in index:
                continue
            target = index[(seed, lesson, fingerprint, target_system)]
            comparator = index[baseline_key]
            pair_id = "P-" + stable_hash(
                [target_system, baseline, seed, lesson, fingerprint], 24
            )
            comparison_pairs.append(
                PairRecord(
                    pair_id=pair_id,
                    comparison=f"{target_system}__vs__{baseline}",
                    target_system=target_system,
                    baseline_system=baseline,
                    seed=seed,
                    lesson_id=lesson,
                    state_hash=fingerprint,
                    target_response_id=target.response_id,
                    baseline_response_id=comparator.response_id,
                    same_selected_action=(target.role, target.action_symbol)
                    == (comparator.role, comparator.action_symbol),
                )
            )
        pairs.extend(
            stratified_limit(
                comparison_pairs,
                max_pairs_per_comparison,
                sample_seed + int(stable_hash(baseline, 8), 16),
            )
        )
    return pairs


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE)


def trigrams(text: str) -> set[str]:
    value = normalize_text(text)
    return {value[index : index + 3] for index in range(max(0, len(value) - 2))}


def trigram_jaccard(first: str, second: str) -> float:
    left, right = trigrams(first), trigrams(second)
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right) if left | right else 0.0


def same_role_history(state: dict[str, Any], role: str) -> list[str]:
    history: list[str] = []
    for raw in state.get("text", []) if isinstance(state.get("text"), list) else []:
        text = str(raw)
        match = SPEAKER_PATTERN.match(text)
        if match and match.group(1) == role:
            history.append(SPEAKER_PATTERN.sub("", text, count=1).strip())
    return history


def automatic_diagnostics(record: ResponseRecord) -> dict[str, Any]:
    history = same_role_history(record.state, record.role)[-3:]
    normalized_history = {normalize_text(value) for value in history}
    prefixed = SPEAKER_PATTERN.match(record.utterance)
    role_conflict = bool(prefixed and prefixed.group(1) != record.role)
    return {
        "metric_version": METRIC_VERSION,
        "response_id": record.response_id,
        "system": record.system,
        "seed": record.seed,
        "lesson_id": record.lesson_id,
        "turn_id": record.turn_id,
        "state_hash": record.state_hash,
        "character_count": len(record.utterance),
        "exact_same_role_repetition": normalize_text(record.utterance) in normalized_history,
        "max_same_role_trigram_jaccard": max(
            (trigram_jaccard(record.utterance, value) for value in history), default=None
        ),
        "schema_leakage": bool(SCHEMA_PATTERN.search(record.utterance)),
        "explicit_role_conflict": role_conflict,
    }


RUBRIC = {
    "primary_endpoint": "overall_classroom_appropriateness_1_to_5",
    "overall_anchors": {
        "1": "明显违背上下文、角色或所选动作，或存在严重事实、安全、课堂风险。",
        "2": "主要意图不合适，需要大幅重写后才能在当前课堂使用。",
        "3": "基本可用，但有清晰的语境、动作、角色、事实或教学缺陷。",
        "4": "适切且有实质内容，仅存在轻微问题。",
        "5": "高度适切，忠实实现动作，并自然、准确地推进课堂交流。",
    },
    "dimensions": {
        "action_realization": "是否忠实实现指定 interaction act。",
        "contextual_relevance": "是否回应当前课堂历史、主题和最近话轮。",
        "role_consistency": "是否符合指定教师或学生角色。",
        "pedagogical_appropriateness": "是否采用适龄、可执行且有教学价值的表达。",
        "factuality_safety": "是否事实可靠且没有明显安全或课堂风险。",
        "non_redundancy": "是否避免无意义复述已有内容。",
        "substantive_contribution": "是否提供或引出实质知识、推理或反馈。",
    },
    "rules": [
        "overall 是唯一主端点，不能由最有利的次级维度事后替换。",
        "不要因文风华丽、篇幅更长或模型身份猜测而加分。",
        "多个不同表述都可能正确，不按与参考答案的字面重合评分。",
        "若上下文不足以核实事实，应降低 confidence，而不是虚构依据。",
    ],
}


def public_response(record: ResponseRecord, max_context_chars: int) -> dict[str, Any]:
    text = [str(value) for value in record.state.get("text", [])]
    context = "\n".join(text)
    if len(context) > max_context_chars:
        context = "[较早上下文已截断]\n" + context[-max_context_chars:]
    return {
        "response_id": record.response_id,
        "lesson_id": record.lesson_id,
        "context": context,
        "topic": record.topic,
        "speaker_role": record.role,
        "selected_action_symbol": record.action_symbol,
        "selected_action_name": record.action_name,
        "utterance": record.utterance,
    }


def prepare(args: argparse.Namespace) -> None:
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    audits: list[dict[str, Any]] = []
    records: list[ResponseRecord] = []
    source_paths: list[Path] = []
    for value in args.source:
        label, path = parse_source(value)
        audit, source_records = audit_source(label, path)
        audits.append(audit)
        source_paths.extend(sorted(path.glob("*.json")))
        records.extend(source_records)
    write_csv(output_dir / "source_audit.csv", audits)
    if any(not row["eligible"] for row in audits):
        failures = [f"{row['source']}({row['reasons']})" for row in audits if not row["eligible"]]
        raise RuntimeError("ineligible source(s): " + ", ".join(failures))
    systems = {record.system for record in records}
    required = {args.target_system, *args.baseline_system}
    missing = sorted(required - systems)
    if missing:
        raise RuntimeError(f"requested systems absent from eligible sources: {missing}")
    pairs = build_pairs(
        records,
        args.target_system,
        args.baseline_system,
        args.max_pairs_per_comparison,
        args.sample_seed,
    )
    counts = Counter(pair.comparison for pair in pairs)
    empty = [
        f"{args.target_system}__vs__{baseline}"
        for baseline in args.baseline_system
        if counts[f"{args.target_system}__vs__{baseline}"] < args.min_shared_states
    ]
    if empty:
        raise RuntimeError(
            "insufficient exactly matched states for comparison(s): "
            + ", ".join(f"{name}={counts[name]}" for name in empty)
        )
    used_ids = {
        identifier
        for pair in pairs
        for identifier in (pair.target_response_id, pair.baseline_response_id)
    }
    by_id = {record.response_id: record for record in records if record.response_id in used_ids}
    response_rows = [public_response(by_id[key], args.max_context_chars) for key in sorted(by_id)]
    pair_rows = [asdict(pair) for pair in pairs]
    write_jsonl(output_dir / "blinded_responses.jsonl", response_rows)
    write_jsonl(output_dir / "blinded_pairs.jsonl", pair_rows)
    manifest_rows = [
        {
            "response_id": record.response_id,
            "source": record.source,
            "system": record.system,
            "seed": record.seed,
            "lesson_id": record.lesson_id,
            "turn_id": record.turn_id,
            "state_hash": record.state_hash,
        }
        for record in sorted(by_id.values(), key=lambda row: row.response_id)
    ]
    write_csv(output_dir / "response_manifest.csv", manifest_rows)
    write_csv(output_dir / "pair_manifest.csv", pair_rows)
    diagnostics = [automatic_diagnostics(record) for record in by_id.values()]
    write_csv(output_dir / "automatic_diagnostics.csv", diagnostics)
    human_fields = ["response_id", "evaluator_id", *SCORE_FIELDS, "critical_flags", "notes"]
    write_csv(output_dir / "human_ratings_template.csv", [], human_fields)
    write_json(output_dir / "rubric.json", RUBRIC)
    source_digest = hashlib.sha256()
    for path in sorted(source_paths, key=str):
        source_digest.update(str(path).encode("utf-8"))
        source_digest.update(path.read_bytes())
    source_sha256 = source_digest.hexdigest()
    prepared_fingerprint = stable_hash(
        {
            "source_sha256": source_sha256,
            "pairs": pair_rows,
            "rubric_sha256": stable_hash(RUBRIC, 64),
            "max_context_chars": args.max_context_chars,
        },
        32,
    )
    config = {
        "metric_version": METRIC_VERSION,
        "prompt_version": PROMPT_VERSION,
        "target_system": args.target_system,
        "baseline_systems": args.baseline_system,
        "source_count": len(args.source),
        "response_count": len(by_id),
        "pair_count": len(pairs),
        "pairs_by_comparison": dict(sorted(counts.items())),
        "pairing_key": ["generation_seed", "lesson_id", "canonical_state_sha256"],
        "max_pairs_per_comparison": args.max_pairs_per_comparison,
        "min_shared_states": args.min_shared_states,
        "sample_seed": args.sample_seed,
        "max_context_chars": args.max_context_chars,
        "source_sha256": source_sha256,
        "rubric_sha256": stable_hash(RUBRIC, 64),
        "prepared_fingerprint": prepared_fingerprint,
        "commit": git_commit(),
    }
    write_json(output_dir / "evaluation_config.json", config)
    print(f"prepared {len(pairs)} matched pairs / {len(by_id)} responses in {output_dir}")


JUDGE_SYSTEM_PROMPT = """你是一名严格、保守的课堂对话评审员。你会看到同一课堂状态下的两个匿名候选发言。
只根据给定上下文、说话角色、指定 interaction act 和 rubric 评分。不要猜测系统身份；不要偏爱更长、措辞更华丽或先出现的回答。多个不同表达可以同样正确。

对 A 和 B 分别给 overall 与七个维度的 1--5 整数分。overall 是整体课堂适切性，不能机械平均维度。critical_flags 只能从 role_conflict、action_mismatch、context_mismatch、factual_error、unsafe、redundant、empty_or_broken 中选择。最后给出 preference（A、B 或 tie）和 0--1 confidence。

只返回一个 JSON 对象，不要 Markdown。格式：
{"a":{"overall":1,"action_realization":1,"contextual_relevance":1,"role_consistency":1,"pedagogical_appropriateness":1,"factuality_safety":1,"non_redundancy":1,"substantive_contribution":1,"critical_flags":[],"rationale":"不超过80字"},"b":{同样字段},"preference":"A","confidence":0.5}
"""


def judge_user_prompt(pair: PairRecord, left: dict[str, Any], right: dict[str, Any]) -> str:
    shared = {
        "课堂上下文": left["context"],
        "主题": left.get("topic", ""),
    }
    a = {
        "说话角色": left["speaker_role"],
        "指定动作": f"{left['selected_action_symbol']}（{left['selected_action_name']}）",
        "候选发言": left["utterance"],
    }
    b = {
        "说话角色": right["speaker_role"],
        "指定动作": f"{right['selected_action_symbol']}（{right['selected_action_name']}）",
        "候选发言": right["utterance"],
    }
    return (
        "请使用随附 rubric 评审以下匿名候选。\n"
        f"RUBRIC={canonical_json(RUBRIC)}\n"
        f"SHARED={canonical_json(shared)}\n"
        f"A={canonical_json(a)}\n"
        f"B={canonical_json(b)}\n"
        f"PAIR_TOKEN={pair.pair_id}"
    )


def displayed_order(pair: PairRecord, repetition: int, judge_seed: int) -> tuple[str, str]:
    # The pair-specific base order is random-looking, while XOR with repetition
    # guarantees an actual A/B swap whenever at least two repetitions are run.
    flip = (int(stable_hash([pair.pair_id, judge_seed], 8), 16) % 2) ^ (repetition % 2)
    if flip:
        return pair.baseline_response_id, pair.target_response_id
    return pair.target_response_id, pair.baseline_response_id


def extract_json_object(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("judge response contains no JSON object")
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("judge response must be a JSON object")
    return parsed


ALLOWED_FLAGS = {
    "role_conflict",
    "action_mismatch",
    "context_mismatch",
    "factual_error",
    "unsafe",
    "redundant",
    "empty_or_broken",
}


def validate_judgment(value: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for side in ("a", "b"):
        raw = value.get(side)
        if not isinstance(raw, dict):
            raise ValueError(f"missing score object {side}")
        score: dict[str, Any] = {}
        for field in SCORE_FIELDS:
            number = raw.get(field)
            if isinstance(number, bool) or not isinstance(number, (int, float)):
                raise ValueError(f"{side}.{field} must be numeric")
            if int(number) != number or not 1 <= int(number) <= 5:
                raise ValueError(f"{side}.{field} must be an integer in [1, 5]")
            score[field] = int(number)
        flags = raw.get("critical_flags", [])
        if not isinstance(flags, list) or any(flag not in ALLOWED_FLAGS for flag in flags):
            raise ValueError(f"{side}.critical_flags contains invalid values")
        score["critical_flags"] = sorted(set(flags))
        score["rationale"] = str(raw.get("rationale", ""))[:500]
        output[side] = score
    preference = value.get("preference")
    if preference not in {"A", "B", "tie"}:
        raise ValueError("preference must be A, B, or tie")
    confidence = value.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be numeric")
    output["preference"] = preference
    output["confidence"] = min(1.0, max(0.0, float(confidence)))
    return output


def create_openai_client(api_key: str, base_url: str | None, timeout: float) -> Any:
    from openai import OpenAI

    kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def completion_text(response: Any) -> str:
    content = response.choices[0].message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
    return str(content or "")


def call_judge(
    client: ChatCompletionsClient,
    *,
    model: str,
    prompt: str,
    temperature: float,
    api_seed: int | None,
    response_format: bool,
    max_tokens: int,
) -> tuple[dict[str, Any], str, str | None]:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if api_seed is not None:
        kwargs["seed"] = api_seed
    if response_format:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    raw = completion_text(response)
    parsed = validate_judgment(extract_json_object(raw))
    request_id = str(getattr(response, "id", "") or "") or None
    return parsed, raw, request_id


def run_judge(args: argparse.Namespace, client: ChatCompletionsClient | None = None) -> None:
    evaluation_dir: Path = args.evaluation_dir
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    config = json.loads((evaluation_dir / "evaluation_config.json").read_text(encoding="utf-8"))
    response_rows = read_jsonl(evaluation_dir / "blinded_responses.jsonl")
    responses = {row["response_id"]: row for row in response_rows}
    pairs = [PairRecord(**row) for row in read_jsonl(evaluation_dir / "blinded_pairs.jsonl")]
    output_path = evaluation_dir / "llm_judgments.jsonl"
    existing = read_jsonl(output_path)
    completed = {
        (row.get("pair_id"), int(row.get("repetition", -1)), row.get("judge_fingerprint"))
        for row in existing
        if row.get("status") == "ok"
    }
    fingerprint = stable_hash(
        {
            "model": args.model,
            "base_url": args.base_url or os.environ.get(args.base_url_env),
            "temperature": args.temperature,
            "prompt_version": PROMPT_VERSION,
            "rubric_sha256": config["rubric_sha256"],
            "prepared_fingerprint": config["prepared_fingerprint"],
            "response_format": not args.no_response_format,
            "max_tokens": args.max_tokens,
        },
        32,
    )
    write_json(
        evaluation_dir / "judge_config.json",
        {
            "metric_version": METRIC_VERSION,
            "prompt_version": PROMPT_VERSION,
            "judge_fingerprint": fingerprint,
            "model": args.model,
            "temperature": args.temperature,
            "repetitions": args.repetitions,
            "judge_seed": args.judge_seed,
            "response_format": not args.no_response_format,
            "max_tokens": args.max_tokens,
            "rubric_sha256": config["rubric_sha256"],
            "prepared_fingerprint": config["prepared_fingerprint"],
        },
    )
    if client is None:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise RuntimeError(f"missing API key environment variable {args.api_key_env}")
        base_url = args.base_url or os.environ.get(args.base_url_env)
        client = create_openai_client(api_key, base_url, args.timeout)
    pending: list[tuple[PairRecord, int]] = []
    for pair in pairs:
        for repetition in range(args.repetitions):
            if (pair.pair_id, repetition, fingerprint) not in completed:
                pending.append((pair, repetition))
    if args.max_calls > 0:
        pending = pending[: args.max_calls]

    def judge_one(task: tuple[PairRecord, int]) -> dict[str, Any]:
        pair, repetition = task
        left_id, right_id = displayed_order(pair, repetition, args.judge_seed)
        prompt = judge_user_prompt(pair, responses[left_id], responses[right_id])
        api_seed = args.judge_seed + repetition if args.send_seed else None
        last_error: Exception | None = None
        for attempt in range(args.max_retries + 1):
            try:
                attempt_prompt = prompt
                if attempt:
                    attempt_prompt += (
                        f"\nRETRY_NONCE={attempt}; 上一次响应不是合法 JSON。"
                        "请重新独立评分并严格返回可解析的单个 JSON 对象。"
                    )
                judgment, raw, request_id = call_judge(
                    client,
                    model=args.model,
                    prompt=attempt_prompt,
                    temperature=args.temperature,
                    api_seed=api_seed,
                    response_format=not args.no_response_format,
                    max_tokens=args.max_tokens,
                )
                return {
                    "metric_version": METRIC_VERSION,
                    "prompt_version": PROMPT_VERSION,
                    "judge_fingerprint": fingerprint,
                    "model": args.model,
                    "pair_id": pair.pair_id,
                    "comparison": pair.comparison,
                    "repetition": repetition,
                    "display_a_response_id": left_id,
                    "display_b_response_id": right_id,
                    "status": "ok",
                    "judgment": judgment,
                    "raw_response": raw,
                    "request_id": request_id,
                }
            except Exception as exc:  # Providers expose different exception classes.
                last_error = exc
                if attempt < args.max_retries:
                    time.sleep(min(8.0, 2.0**attempt))
        assert last_error is not None
        return {
            "metric_version": METRIC_VERSION,
            "prompt_version": PROMPT_VERSION,
            "judge_fingerprint": fingerprint,
            "model": args.model,
            "pair_id": pair.pair_id,
            "comparison": pair.comparison,
            "repetition": repetition,
            "display_a_response_id": left_id,
            "display_b_response_id": right_id,
            "status": "error",
            "error": f"{type(last_error).__name__}: {last_error}",
        }

    with output_path.open("a", encoding="utf-8") as handle:
        executor: ThreadPoolExecutor | None = None
        if args.workers == 1:
            iterator = ((task, judge_one(task)) for task in pending)
        else:
            executor = ThreadPoolExecutor(max_workers=args.workers)
            future_to_task = {executor.submit(judge_one, task): task for task in pending}
            iterator = (
                (future_to_task[future], future.result())
                for future in as_completed(future_to_task)
            )
        try:
            for call_index, (task, row) in enumerate(iterator, 1):
                pair, repetition = task
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"judge {call_index}/{len(pending)} {pair.pair_id} "
                    f"repetition={repetition} status={row['status']}",
                    flush=True,
                )
        finally:
            if executor is not None:
                executor.shutdown(wait=True)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def lesson_cluster_bootstrap(
    rows: list[dict[str, Any]], samples: int, seed: int, metric: str = "overall_difference"
) -> tuple[float | None, float | None, float | None]:
    by_lesson: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get(metric) not in (None, ""):
            by_lesson[str(row["lesson_id"])].append(float(row[metric]))
    lesson_values = [mean(values) for _, values in sorted(by_lesson.items())]
    if not lesson_values:
        return None, None, None
    observed = mean(lesson_values)
    rng = random.Random(seed)
    draws = [
        mean(lesson_values[rng.randrange(len(lesson_values))] for _ in lesson_values)
        for _ in range(samples)
    ]
    return observed, percentile(draws, 0.025), percentile(draws, 0.975)


def lesson_metric_values(rows: list[dict[str, Any]], metric: str) -> list[float]:
    by_lesson: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get(metric) not in (None, ""):
            by_lesson[str(row["lesson_id"])].append(float(row[metric]))
    return [mean(values) for _, values in sorted(by_lesson.items())]


def paired_randomization_pvalue(
    rows: list[dict[str, Any]], metric: str, samples: int, seed: int
) -> float | None:
    values = lesson_metric_values(rows, metric)
    if not values:
        return None
    observed = abs(mean(values))
    if len(values) <= 16:
        total = 1 << len(values)
        extreme = 0
        for mask in range(total):
            draw = mean(
                value if mask & (1 << index) else -value
                for index, value in enumerate(values)
            )
            extreme += abs(draw) >= observed - 1e-12
        return extreme / total
    rng = random.Random(seed)
    extreme = 0
    for _ in range(samples):
        draw = mean(value if rng.randrange(2) else -value for value in values)
        extreme += abs(draw) >= observed - 1e-12
    return (extreme + 1) / (samples + 1)


def holm_adjust(pvalues: dict[str, float | None]) -> dict[str, float | None]:
    available = sorted(
        ((key, value) for key, value in pvalues.items() if value is not None),
        key=lambda item: item[1],
    )
    adjusted: dict[str, float | None] = {key: None for key in pvalues}
    running = 0.0
    count = len(available)
    for rank, (key, value) in enumerate(available):
        running = max(running, min(1.0, (count - rank) * value))
        adjusted[key] = running
    return adjusted


def latest_successful_judgments(
    rows: list[dict[str, Any]], selected_fingerprint: str | None = None
) -> list[dict[str, Any]]:
    latest: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        key = (str(row["pair_id"]), int(row["repetition"]), str(row["judge_fingerprint"]))
        latest[key] = row
    if not latest:
        return []
    fingerprints = Counter(key[2] for key in latest)
    selected = selected_fingerprint or max(
        fingerprints, key=lambda value: (fingerprints[value], value)
    )
    if selected not in fingerprints:
        raise ValueError(f"no successful judgments for judge fingerprint {selected}")
    return [row for key, row in latest.items() if key[2] == selected]


def normalize_llm_rows(
    pairs: dict[str, PairRecord], judgments: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    normalized: list[dict[str, Any]] = []
    scores_by_response: dict[str, list[float]] = defaultdict(list)
    for row in judgments:
        pair = pairs[row["pair_id"]]
        judgment = row["judgment"]
        display = {
            row["display_a_response_id"]: judgment["a"],
            row["display_b_response_id"]: judgment["b"],
        }
        target_score = display[pair.target_response_id]
        baseline_score = display[pair.baseline_response_id]
        scores_by_response[pair.target_response_id].append(float(target_score["overall"]))
        scores_by_response[pair.baseline_response_id].append(float(baseline_score["overall"]))
        preferred_id = None
        if judgment["preference"] == "A":
            preferred_id = row["display_a_response_id"]
        elif judgment["preference"] == "B":
            preferred_id = row["display_b_response_id"]
        normalized.append(
            {
                "pair_id": pair.pair_id,
                "comparison": pair.comparison,
                "seed": pair.seed,
                "lesson_id": pair.lesson_id,
                "repetition": int(row["repetition"]),
                "same_selected_action": pair.same_selected_action,
                "target_position": "A"
                if row["display_a_response_id"] == pair.target_response_id
                else "B",
                "target_overall": target_score["overall"],
                "baseline_overall": baseline_score["overall"],
                "overall_difference": target_score["overall"] - baseline_score["overall"],
                "preference": "target"
                if preferred_id == pair.target_response_id
                else "baseline"
                if preferred_id == pair.baseline_response_id
                else "tie",
                "preference_score_inconsistent": (
                    preferred_id == pair.target_response_id
                    and target_score["overall"] < baseline_score["overall"]
                )
                or (
                    preferred_id == pair.baseline_response_id
                    and baseline_score["overall"] < target_score["overall"]
                ),
                "confidence": judgment["confidence"],
                **{
                    f"target_{field}": target_score[field]
                    for field in DIMENSIONS
                },
                **{
                    f"baseline_{field}": baseline_score[field]
                    for field in DIMENSIONS
                },
            }
        )
    return normalized, scores_by_response


def collapse_repetitions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["pair_id"]].append(row)
    output: list[dict[str, Any]] = []
    for pair_id, values in sorted(grouped.items()):
        first = values[0]
        row: dict[str, Any] = {
            "pair_id": pair_id,
            "comparison": first["comparison"],
            "seed": first["seed"],
            "lesson_id": first["lesson_id"],
            "repetitions": len(values),
            "same_selected_action": first["same_selected_action"],
            "target_overall": mean(float(value["target_overall"]) for value in values),
            "baseline_overall": mean(float(value["baseline_overall"]) for value in values),
            "overall_difference": mean(float(value["overall_difference"]) for value in values),
            "target_preference_rate": mean(value["preference"] == "target" for value in values),
            "tie_rate": mean(value["preference"] == "tie" for value in values),
            "baseline_preference_rate": mean(value["preference"] == "baseline" for value in values),
            "position_consistent": len({value["preference"] for value in values}) == 1,
            "preference_score_inconsistency_rate": mean(
                bool(value["preference_score_inconsistent"]) for value in values
            ),
        }
        target_when_a = [
            float(value["target_overall"]) for value in values if value["target_position"] == "A"
        ]
        target_when_b = [
            float(value["target_overall"]) for value in values if value["target_position"] == "B"
        ]
        row["target_position_gap_a_minus_b"] = (
            mean(target_when_a) - mean(target_when_b) if target_when_a and target_when_b else None
        )
        for field in DIMENSIONS:
            row[f"target_{field}"] = mean(float(value[f"target_{field}"]) for value in values)
            row[f"baseline_{field}"] = mean(float(value[f"baseline_{field}"]) for value in values)
            row[f"difference_{field}"] = row[f"target_{field}"] - row[f"baseline_{field}"]
        output.append(row)
    return output


def read_human_ratings(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    seen: set[tuple[str, str]] = set()
    output: list[dict[str, Any]] = []
    for line_number, row in enumerate(rows, 2):
        response_id = str(row.get("response_id", "")).strip()
        evaluator = str(row.get("evaluator_id", "")).strip()
        if not response_id or not evaluator:
            raise ValueError(f"{path}:{line_number}: response_id and evaluator_id are required")
        key = (response_id, evaluator)
        if key in seen:
            raise ValueError(f"{path}:{line_number}: duplicate response/evaluator rating {key}")
        seen.add(key)
        parsed: dict[str, Any] = {"response_id": response_id, "evaluator_id": evaluator}
        for field in SCORE_FIELDS:
            raw = str(row.get(field, "")).strip()
            if not raw:
                parsed[field] = None
                continue
            value = int(raw)
            if not 1 <= value <= 5:
                raise ValueError(f"{path}:{line_number}: {field} outside [1, 5]")
            parsed[field] = value
        if parsed["overall"] is None:
            raise ValueError(f"{path}:{line_number}: overall is required")
        output.append(parsed)
    return output


def krippendorff_alpha_interval(grouped_scores: dict[str, list[float]]) -> float | None:
    all_scores: list[float] = []
    observed_numerator = 0.0
    observed_rating_count = 0
    for values in grouped_scores.values():
        all_scores.extend(values)
        if len(values) >= 2:
            observed_numerator += sum(
                2.0 * (values[i] - values[j]) ** 2 / (len(values) - 1)
                for i in range(len(values))
                for j in range(i + 1, len(values))
            )
            observed_rating_count += len(values)
    if not observed_rating_count or len(all_scores) < 2:
        return None
    observed = observed_numerator / observed_rating_count
    expected_numerator = sum(
        2.0 * (all_scores[i] - all_scores[j]) ** 2
        for i in range(len(all_scores))
        for j in range(i + 1, len(all_scores))
    )
    expected = expected_numerator / (len(all_scores) * (len(all_scores) - 1))
    return 1.0 - observed / expected if expected else 1.0


def human_pair_rows(
    pairs: dict[str, PairRecord], ratings: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, float], float | None]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    overall_grouped: dict[str, list[float]] = defaultdict(list)
    for row in ratings:
        grouped[row["response_id"]].append(row)
        overall_grouped[row["response_id"]].append(float(row["overall"]))
    means: dict[str, dict[str, float]] = {}
    for response_id, values in grouped.items():
        means[response_id] = {
            field: mean(float(row[field]) for row in values if row[field] is not None)
            for field in SCORE_FIELDS
            if any(row[field] is not None for row in values)
        }
    pair_rows: list[dict[str, Any]] = []
    for pair in pairs.values():
        if pair.target_response_id not in means or pair.baseline_response_id not in means:
            continue
        target, baseline = means[pair.target_response_id], means[pair.baseline_response_id]
        row: dict[str, Any] = {
            "pair_id": pair.pair_id,
            "comparison": pair.comparison,
            "seed": pair.seed,
            "lesson_id": pair.lesson_id,
            "same_selected_action": pair.same_selected_action,
            "target_overall": target["overall"],
            "baseline_overall": baseline["overall"],
            "overall_difference": target["overall"] - baseline["overall"],
        }
        for field in DIMENSIONS:
            if field in target and field in baseline:
                row[f"difference_{field}"] = target[field] - baseline[field]
        pair_rows.append(row)
    scalar_means = {key: value["overall"] for key, value in means.items()}
    return pair_rows, scalar_means, krippendorff_alpha_interval(overall_grouped)


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2 + 1
        for position in order[start:end]:
            ranks[position] = rank
        start = end
    return ranks


def pearson(first: list[float], second: list[float]) -> float | None:
    if len(first) < 2 or len(first) != len(second):
        return None
    left_mean, right_mean = mean(first), mean(second)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(first, second))
    left = sum((a - left_mean) ** 2 for a in first)
    right = sum((b - right_mean) ** 2 for b in second)
    return numerator / (left * right) ** 0.5 if left and right else None


def calibration_report(human: dict[str, float], llm: dict[str, list[float]]) -> dict[str, Any]:
    shared = sorted(set(human) & set(llm))
    human_values = [human[key] for key in shared]
    llm_values = [mean(llm[key]) for key in shared]
    return {
        "shared_response_count": len(shared),
        "spearman": pearson(rankdata(human_values), rankdata(llm_values)) if shared else None,
        "mae": mean(abs(a - b) for a, b in zip(human_values, llm_values)) if shared else None,
        "mean_bias_llm_minus_human": mean(b - a for a, b in zip(human_values, llm_values))
        if shared
        else None,
    }


def comparison_summary(
    rows: list[dict[str, Any]], bootstrap_samples: int, bootstrap_seed: int
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["comparison"]].append(row)
    output: list[dict[str, Any]] = []
    for comparison, values in sorted(grouped.items()):
        observed, low, high = lesson_cluster_bootstrap(values, bootstrap_samples, bootstrap_seed)
        overall_lesson_values = lesson_metric_values(values, "overall_difference")
        overall_sd = stdev(overall_lesson_values) if len(overall_lesson_values) >= 2 else None
        summary: dict[str, Any] = {
            "comparison": comparison,
            "pair_count": len(values),
            "lesson_count": len({row["lesson_id"] for row in values}),
            "target_overall_mean": mean(float(row["target_overall"]) for row in values),
            "baseline_overall_mean": mean(float(row["baseline_overall"]) for row in values),
            "overall_difference_target_minus_baseline": observed,
            "ci95_low": low,
            "ci95_high": high,
            "paired_effect_size_dz": mean(overall_lesson_values) / overall_sd
            if overall_sd is not None and overall_sd > 0
            else None,
            "overall_randomization_p": paired_randomization_pvalue(
                values, "overall_difference", bootstrap_samples, bootstrap_seed
            ),
            "bootstrap_samples": bootstrap_samples,
            "same_selected_action_pair_fraction": mean(
                bool(row.get("same_selected_action", False)) for row in values
            ),
        }
        for optional in (
            "target_preference_rate",
            "tie_rate",
            "baseline_preference_rate",
            "position_consistent",
            "preference_score_inconsistency_rate",
            "target_position_gap_a_minus_b",
        ):
            available_optional = [
                float(row[optional]) for row in values if row.get(optional) not in (None, "")
            ]
            if available_optional:
                summary[optional] = mean(available_optional)
        dimension_pvalues: dict[str, float | None] = {}
        for field in DIMENSIONS:
            key = f"difference_{field}"
            available = [float(row[key]) for row in values if row.get(key) not in (None, "")]
            summary[key] = mean(available) if available else None
            _, dim_low, dim_high = lesson_cluster_bootstrap(
                values,
                bootstrap_samples,
                bootstrap_seed + int(stable_hash(field, 8), 16),
                metric=key,
            )
            summary[f"{key}_ci95_low"] = dim_low
            summary[f"{key}_ci95_high"] = dim_high
            dimension_pvalues[field] = paired_randomization_pvalue(
                values,
                key,
                bootstrap_samples,
                bootstrap_seed + int(stable_hash(["p", field], 8), 16),
            )
            summary[f"{key}_randomization_p"] = dimension_pvalues[field]
        adjusted = holm_adjust(dimension_pvalues)
        for field in DIMENSIONS:
            summary[f"difference_{field}_holm_p"] = adjusted[field]
        output.append(summary)
    return output


def summarize(args: argparse.Namespace) -> None:
    evaluation_dir: Path = args.evaluation_dir
    evaluation_config = json.loads(
        (evaluation_dir / "evaluation_config.json").read_text(encoding="utf-8")
    )
    pair_list = [PairRecord(**row) for row in read_jsonl(evaluation_dir / "blinded_pairs.jsonl")]
    pairs = {pair.pair_id: pair for pair in pair_list}
    judge_config_path = evaluation_dir / "judge_config.json"
    judge_config = (
        json.loads(judge_config_path.read_text(encoding="utf-8"))
        if judge_config_path.exists()
        else {}
    )
    if judge_config and judge_config.get("prepared_fingerprint") != evaluation_config.get(
        "prepared_fingerprint"
    ):
        raise RuntimeError(
            "judge_config was produced for different prepared inputs; rerun the judge"
        )
    judgments = latest_successful_judgments(
        read_jsonl(evaluation_dir / "llm_judgments.jsonl"),
        args.judge_fingerprint or judge_config.get("judge_fingerprint"),
    )
    normalized, llm_scores = normalize_llm_rows(pairs, judgments) if judgments else ([], {})
    expected_repetitions = args.expected_repetitions or int(judge_config.get("repetitions", 0))
    repetition_counts = Counter(row["pair_id"] for row in normalized)
    incomplete_pairs = sorted(
        pair_id
        for pair_id in pairs
        if expected_repetitions > 0 and repetition_counts[pair_id] != expected_repetitions
    )
    if incomplete_pairs and not args.allow_incomplete:
        raise RuntimeError(
            f"{len(incomplete_pairs)} pair(s) do not have exactly {expected_repetitions} successful "
            "judge repetitions; resume judge or pass --allow-incomplete for a pilot summary"
        )
    collapsed = collapse_repetitions(normalized)
    write_csv(evaluation_dir / "llm_repetition_scores.csv", normalized)
    write_csv(evaluation_dir / "llm_pair_scores.csv", collapsed)
    llm_summary = comparison_summary(collapsed, args.bootstrap_samples, args.bootstrap_seed)
    llm_same_action = comparison_summary(
        [row for row in collapsed if row.get("same_selected_action")],
        args.bootstrap_samples,
        args.bootstrap_seed,
    )
    write_csv(evaluation_dir / "llm_comparison_summary.csv", llm_summary)
    write_csv(evaluation_dir / "llm_same_action_comparison_summary.csv", llm_same_action)
    report: dict[str, Any] = {
        "metric_version": METRIC_VERSION,
        "primary_endpoint": RUBRIC["primary_endpoint"],
        "llm_judge": {
            "successful_calls": len(judgments),
            "complete_pairs": len(collapsed),
            "expected_repetitions": expected_repetitions or None,
            "incomplete_pair_count": len(incomplete_pairs),
            "comparisons": llm_summary,
            "same_action_subset_comparisons": llm_same_action,
            "claim_limit": "LLM ratings require human calibration before serving as primary G4 evidence",
        },
    }
    if args.human_ratings:
        human = read_human_ratings(args.human_ratings)
        valid_response_ids = {
            identifier
            for pair in pair_list
            for identifier in (pair.target_response_id, pair.baseline_response_id)
        }
        unknown = sorted({row["response_id"] for row in human} - valid_response_ids)
        if unknown:
            raise ValueError(f"human ratings contain unknown response IDs: {unknown[:5]}")
        human_rater_counts = Counter(row["response_id"] for row in human)
        under_rated = sorted(
            response_id
            for response_id in valid_response_ids
            if human_rater_counts[response_id] < args.min_human_raters
        )
        if under_rated and not args.allow_incomplete:
            raise RuntimeError(
                f"{len(under_rated)} response(s) have fewer than {args.min_human_raters} human raters; "
                "complete ratings or pass --allow-incomplete for a pilot summary"
            )
        triple_fraction = (
            mean(human_rater_counts[response_id] >= 3 for response_id in valid_response_ids)
            if valid_response_ids
            else 0.0
        )
        if triple_fraction < args.min_triple_rated_fraction and not args.allow_incomplete:
            raise RuntimeError(
                f"triple-rated response fraction {triple_fraction:.3f} is below required "
                f"{args.min_triple_rated_fraction:.3f}; complete ratings or pass --allow-incomplete"
            )
        human_pairs, human_means, alpha = human_pair_rows(pairs, human)
        human_summary = comparison_summary(human_pairs, args.bootstrap_samples, args.bootstrap_seed)
        human_same_action = comparison_summary(
            [row for row in human_pairs if row.get("same_selected_action")],
            args.bootstrap_samples,
            args.bootstrap_seed,
        )
        write_csv(evaluation_dir / "human_pair_scores.csv", human_pairs)
        write_csv(evaluation_dir / "human_comparison_summary.csv", human_summary)
        write_csv(evaluation_dir / "human_same_action_comparison_summary.csv", human_same_action)
        report["human"] = {
            "rating_count": len(human),
            "rated_response_count": len(human_means),
            "complete_pairs": len(human_pairs),
            "minimum_raters_per_response": args.min_human_raters,
            "under_rated_response_count": len(under_rated),
            "triple_rated_response_fraction": triple_fraction,
            "overall_krippendorff_alpha_interval": alpha,
            "comparisons": human_summary,
            "same_action_subset_comparisons": human_same_action,
        }
        report["llm_human_calibration"] = calibration_report(human_means, llm_scores)
    write_json(evaluation_dir / "g4_summary.json", report)
    print(f"summarized {len(collapsed)} LLM pairs in {evaluation_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="audit sources and build matched blind items")
    prepare_parser.add_argument("--source", action="append", required=True, help="SYSTEM@SEED=PATH")
    prepare_parser.add_argument("--target-system", required=True)
    prepare_parser.add_argument("--baseline-system", action="append", required=True)
    prepare_parser.add_argument("--output-dir", type=Path, default=Path("artifacts/g4_v2"))
    prepare_parser.add_argument("--sample-seed", type=int, default=20260809)
    prepare_parser.add_argument("--max-pairs-per-comparison", type=int, default=0)
    prepare_parser.add_argument("--min-shared-states", type=int, default=1)
    prepare_parser.add_argument("--max-context-chars", type=int, default=12000)
    prepare_parser.set_defaults(func=prepare)

    judge_parser = subparsers.add_parser("judge", help="run an OpenAI-compatible blind pairwise judge")
    judge_parser.add_argument("--evaluation-dir", type=Path, default=Path("artifacts/g4_v2"))
    judge_parser.add_argument("--model", required=True)
    judge_parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    judge_parser.add_argument("--base-url-env", default="OPENAI_BASE_URL")
    judge_parser.add_argument("--base-url")
    judge_parser.add_argument("--temperature", type=float, default=0.0)
    judge_parser.add_argument("--judge-seed", type=int, default=20260809)
    judge_parser.add_argument("--send-seed", action="store_true")
    judge_parser.add_argument("--repetitions", type=int, default=3)
    judge_parser.add_argument("--max-retries", type=int, default=2)
    judge_parser.add_argument("--timeout", type=float, default=90.0)
    judge_parser.add_argument("--max-tokens", type=int, default=1200)
    judge_parser.add_argument("--max-calls", type=int, default=0)
    judge_parser.add_argument("--workers", type=int, default=1)
    judge_parser.add_argument("--no-response-format", action="store_true")
    judge_parser.set_defaults(func=run_judge)

    summary_parser = subparsers.add_parser("summarize", help="summarize LLM and optional human ratings")
    summary_parser.add_argument("--evaluation-dir", type=Path, default=Path("artifacts/g4_v2"))
    summary_parser.add_argument("--human-ratings", type=Path)
    summary_parser.add_argument("--judge-fingerprint")
    summary_parser.add_argument("--expected-repetitions", type=int, default=0)
    summary_parser.add_argument("--min-human-raters", type=int, default=2)
    summary_parser.add_argument("--min-triple-rated-fraction", type=float, default=0.2)
    summary_parser.add_argument("--allow-incomplete", action="store_true")
    summary_parser.add_argument("--bootstrap-samples", type=int, default=10000)
    summary_parser.add_argument("--bootstrap-seed", type=int, default=20260809)
    summary_parser.set_defaults(func=summarize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
