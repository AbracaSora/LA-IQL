"""Hard-gate a fixed-state LA-IQL vs LM-likelihood shared-pool comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.g1_baselines import json_hash, validate_candidate_pool


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def record_index(trajectory: dict[str, Any], path: Path) -> dict[str, dict[str, Any]]:
    records = trajectory.get("turn_records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} has no turn_records")
    output: dict[str, dict[str, Any]] = {}
    for raw in records:
        if not isinstance(raw, dict) or not isinstance(raw.get("state"), dict):
            raise ValueError(f"invalid turn record in {path}")
        state_hash = json_hash(raw["state"])
        if raw.get("state_hash") != state_hash:
            raise ValueError(f"state hash mismatch in {path}, turn={raw.get('turn_id')}")
        if state_hash in output:
            raise ValueError(f"duplicate fixed state in {path}: {state_hash}")
        output[state_hash] = raw
    return output


def pool_record_index(artifact: dict[str, Any], path: Path) -> dict[str, dict[str, Any]]:
    records = artifact.get("state_records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} has no state_records")
    output: dict[str, dict[str, Any]] = {}
    for raw in records:
        if not isinstance(raw, dict) or not isinstance(raw.get("state"), dict):
            raise ValueError(f"invalid frozen state record in {path}")
        state_hash = json_hash(raw["state"])
        if raw.get("state_hash") != state_hash or state_hash in output:
            raise ValueError(f"invalid or duplicate state hash in {path}")
        output[state_hash] = raw
    return output


def validate_selection(record: dict[str, Any], expected_per_role: int, path: Path) -> None:
    pool = validate_candidate_pool(
        record.get("candidate_pool"), expected_per_role=expected_per_role
    )
    if record.get("candidate_pool_hash") != json_hash(pool):
        raise ValueError(f"candidate pool hash mismatch in {path}")
    selected_id = record.get("selected_candidate_id")
    selected = next((item for item in pool if item["candidate_id"] == selected_id), None)
    if selected is None:
        raise ValueError(f"selected_candidate_id={selected_id!r} absent from pool in {path}")
    if record.get("selected_action") != [selected["role"], selected["symbol"]]:
        raise ValueError(f"selected action does not match candidate in {path}")
    if record.get("selected_utterance") != selected["utterance"]:
        raise ValueError(f"selected utterance does not match candidate in {path}")


def audit(
    *,
    pool_dir: Path,
    lm_dir: Path,
    laiql_dir: Path,
    seed: int,
    expected_lessons: int,
    expected_states_per_lesson: int,
    expected_per_role: int,
) -> dict[str, Any]:
    pool_files = {path.name: path for path in pool_dir.glob("*.json")}
    lm_files = {path.name: path for path in lm_dir.glob("*.json")}
    laiql_files = {path.name: path for path in laiql_dir.glob("*.json")}
    expected_names = set(pool_files)
    if len(expected_names) != expected_lessons:
        raise ValueError(f"expected {expected_lessons} pool lessons, found {len(expected_names)}")
    if set(lm_files) != expected_names:
        raise ValueError(f"LM lesson files differ from pool files: {sorted(set(lm_files) ^ expected_names)}")
    if set(laiql_files) != expected_names:
        raise ValueError(
            f"LA-IQL lesson files differ from pool files: {sorted(set(laiql_files) ^ expected_names)}"
        )

    pair_count = 0
    pool_hashes: set[str] = set()
    contract_hashes: set[str] = set()
    for name in sorted(expected_names):
        pool_artifact = load_json(pool_files[name])
        lm = load_json(lm_files[name])
        laiql = load_json(laiql_files[name])
        if int(pool_artifact.get("generation_seed", -1)) != seed:
            raise ValueError(f"pool seed mismatch in {pool_files[name]}")
        generator_config = pool_artifact.get("generator_config")
        if not isinstance(generator_config, dict):
            raise ValueError(f"missing generator_config in {pool_files[name]}")
        if pool_artifact.get("generator_config_hash") != json_hash(generator_config):
            raise ValueError(f"generator config hash mismatch in {pool_files[name]}")
        if int(generator_config.get("candidates_per_role", -1)) != expected_per_role:
            raise ValueError(f"candidate count contract mismatch in {pool_files[name]}")
        frozen_contract = pool_artifact.get("frozen_contract")
        if not isinstance(frozen_contract, dict) or not frozen_contract.get("sha256"):
            raise ValueError(f"missing frozen experiment contract in {pool_files[name]}")
        contract_hashes.add(str(frozen_contract["sha256"]))
        if lm.get("system_id") != "lm_likelihood_rerank_frozen":
            raise ValueError(f"wrong LM system_id in {lm_files[name]}")
        if laiql.get("system_id") != "la_iql_frozen":
            raise ValueError(f"wrong LA-IQL system_id in {laiql_files[name]}")
        if int(lm.get("generation_seed", -1)) != seed or int(laiql.get("generation_seed", -1)) != seed:
            raise ValueError(f"output seed mismatch for {name}")
        if str(lm.get("lesson_id")) != str(laiql.get("lesson_id")):
            raise ValueError(f"lesson_id mismatch for {name}")

        source_index = pool_record_index(pool_artifact, pool_files[name])
        lm_index = record_index(lm, lm_files[name])
        laiql_index = record_index(laiql, laiql_files[name])
        if set(source_index) != set(lm_index) or set(lm_index) != set(laiql_index):
            raise ValueError(f"state sets differ for {name}")
        if len(lm_index) != expected_states_per_lesson:
            raise ValueError(
                f"expected {expected_states_per_lesson} states in {name}, found {len(lm_index)}"
            )
        for state_hash in sorted(lm_index):
            source_record = source_index[state_hash]
            lm_record = lm_index[state_hash]
            laiql_record = laiql_index[state_hash]
            source_pool = validate_candidate_pool(
                source_record.get("candidate_pool"), expected_per_role=expected_per_role
            )
            source_pool_hash = json_hash(source_pool)
            if source_record.get("candidate_pool_hash") != source_pool_hash:
                raise ValueError(f"source candidate pool hash mismatch for {name} state={state_hash}")
            validate_selection(lm_record, expected_per_role, lm_files[name])
            validate_selection(laiql_record, expected_per_role, laiql_files[name])
            if not (
                source_pool_hash
                == lm_record["candidate_pool_hash"]
                == laiql_record["candidate_pool_hash"]
            ):
                raise ValueError(f"candidate_pool_hash differs for {name} state={state_hash}")
            if not (
                source_pool == lm_record["candidate_pool"] == laiql_record["candidate_pool"]
            ):
                raise ValueError(f"canonical candidate pools differ for {name} state={state_hash}")
            pool_hashes.add(lm_record["candidate_pool_hash"])
            pair_count += 1

    expected_pairs = expected_lessons * expected_states_per_lesson
    if pair_count != expected_pairs:
        raise ValueError(f"expected {expected_pairs} pairs, found {pair_count}")
    if len(contract_hashes) != 1:
        raise ValueError(f"multiple frozen experiment contracts observed: {sorted(contract_hashes)}")
    return {
        "status": "pass",
        "protocol": "fixed_context_shared_candidate_pool",
        "seed": seed,
        "lesson_count": expected_lessons,
        "states_per_lesson": expected_states_per_lesson,
        "pair_count": pair_count,
        "candidates_per_role": expected_per_role,
        "candidate_count_per_state": expected_per_role * 2,
        "unique_candidate_pool_hashes": len(pool_hashes),
        "frozen_contract_sha256": next(iter(contract_hashes)),
        "checks": [
            "same lesson files",
            "same canonical states",
            "same candidate_pool_hash",
            "same canonical candidate_pool",
            "exact candidates per role",
            "selected output belongs to frozen pool",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-pool-dir", type=Path, required=True)
    parser.add_argument("--lm-dir", type=Path, required=True)
    parser.add_argument("--laiql-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--expected-lessons", type=int, default=10)
    parser.add_argument("--expected-states-per-lesson", type=int, default=5)
    parser.add_argument("--expected-per-role", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(
        pool_dir=args.candidate_pool_dir,
        lm_dir=args.lm_dir,
        laiql_dir=args.laiql_dir,
        seed=args.seed,
        expected_lessons=args.expected_lessons,
        expected_states_per_lesson=args.expected_states_per_lesson,
        expected_per_role=args.expected_per_role,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
