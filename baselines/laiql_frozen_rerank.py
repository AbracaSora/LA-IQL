"""Rerank immutable fixed-context candidate pools with the LA-IQL policy.

This command never calls a candidate-generation API.  It is the LA-IQL side
of the controlled selector comparison against ``rerank-lm-frozen``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.g1_baselines import (
    FROZEN_POOL_SCHEMA_VERSION,
    file_sha256,
    json_hash,
    save_json_atomic,
    validate_candidate_pool,
)
from iqlearning.actions import action_to_index, index_to_action
from scripts.inference import inference_rd

DATA_PROVENANCE_FILE = "training_data_provenance.json"
DEFAULT_SPLIT_MANIFEST = ROOT / "artifacts" / "g1_formal" / "split_manifest.json"


def validate_checkpoint_data_provenance(
    checkpoint: Path, split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST
) -> dict[str, Any]:
    """Fail closed when a checkpoint was trained on a different data variant."""

    provenance_path = checkpoint / DATA_PROVENANCE_FILE
    if not provenance_path.is_file():
        raise FileNotFoundError(
            f"checkpoint is missing {DATA_PROVENANCE_FILE}: {checkpoint}. "
            "The existing checkpoint was trained before the DeepSeek rationale rewrite; "
            "retrain stage1-stage3 before G4 evaluation."
        )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    expected = {
        "split_manifest_sha256": file_sha256(split_manifest_path),
        "split_version": manifest.get("split_version"),
        "data_variant": manifest.get("data_variant"),
        "rewritten_data_sha256": manifest.get("rewritten_data_sha256"),
        "rewrite_run_fingerprint": manifest.get("rewrite_run_fingerprint"),
    }
    for field, value in expected.items():
        if provenance.get(field) != value:
            raise RuntimeError(
                f"checkpoint data provenance mismatch for {field}: "
                f"{provenance.get(field)!r} != {value!r}. Retrain before G4 evaluation."
            )
    return provenance


def checkpoint_sha256(checkpoint: Path) -> str:
    """Hash every checkpoint file, including names, for a reproducible identity."""
    files = sorted(path for path in checkpoint.rglob("*") if path.is_file())
    if not files:
        raise FileNotFoundError(f"checkpoint has no files: {checkpoint}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(checkpoint).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def select_candidate_from_policy(
    candidates: list[dict[str, Any]], logits: torch.Tensor
) -> tuple[dict[str, Any], list[float]]:
    scores = [float(logits[action_to_index([item["role"], item["symbol"]])].item()) for item in candidates]
    # Pre-registered deterministic tie break: lowest candidate_id wins exact ties.
    selected_index = max(
        range(len(candidates)),
        key=lambda index: (scores[index], -int(candidates[index]["candidate_id"])),
    )
    return candidates[selected_index], scores


def rerank_artifact(
    artifact: dict[str, Any],
    *,
    pool_path: Path,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    checkpoint: Path,
    checkpoint_hash: str,
    seed: int,
    max_length: int,
    max_new_tokens: int,
    system_id: str,
) -> dict[str, Any]:
    if artifact.get("schema_version") != FROZEN_POOL_SCHEMA_VERSION:
        raise ValueError(f"unsupported frozen pool schema in {pool_path}")
    if int(artifact.get("generation_seed", -1)) != seed:
        raise ValueError(
            f"pool seed mismatch in {pool_path}: expected {seed}, "
            f"found {artifact.get('generation_seed')}"
        )
    generator_config = artifact.get("generator_config")
    if not isinstance(generator_config, dict):
        raise ValueError(f"{pool_path} is missing generator_config")
    if artifact.get("generator_config_hash") != json_hash(generator_config):
        raise ValueError(f"generator config hash mismatch in {pool_path}")
    expected_per_role = int(generator_config.get("candidates_per_role", 0))
    if expected_per_role <= 0:
        raise ValueError(f"invalid candidates_per_role in {pool_path}")
    raw_records = artifact.get("state_records")
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError(f"{pool_path} has no state_records")

    records: list[dict[str, Any]] = []
    rationales: list[str] = []
    for raw in raw_records:
        if not isinstance(raw, dict) or not isinstance(raw.get("state"), dict):
            raise ValueError(f"invalid state record in {pool_path}")
        state = raw["state"]
        state_hash = json_hash(state)
        if raw.get("state_hash") != state_hash:
            raise ValueError(f"state hash mismatch in {pool_path}, turn={raw.get('turn_id')}")
        candidates = validate_candidate_pool(
            raw.get("candidate_pool"), expected_per_role=expected_per_role
        )
        candidate_pool_hash = json_hash(candidates)
        if raw.get("candidate_pool_hash") != candidate_pool_hash:
            raise ValueError(
                f"candidate pool hash mismatch in {pool_path}, turn={raw.get('turn_id')}"
            )

        policy_input = inference_rd.policy_state(
            list(state.get("text", [])), list(state.get("action_history", []))
        )
        logits, raw_end, adjusted_end, end_suppressed, rationale, rationale_closed = (
            inference_rd.score_actions(
                policy_input,
                int(raw.get("turn_id", 1)),
                model=model,
                tokenizer=tokenizer,
                device=device,
                max_new_tokens=max_new_tokens,
                rationale_temperature=0.0,
            )
        )
        selected, candidate_scores = select_candidate_from_policy(candidates, logits)
        action = [selected["role"], selected["symbol"]]
        probabilities = torch.softmax(logits.float(), dim=-1)
        rationales.append(rationale)
        records.append(
            {
                "turn_id": int(raw.get("turn_id", len(records) + 1)),
                "state": state,
                "state_hash": state_hash,
                "rationale": rationale,
                "rationale_closed": rationale_closed,
                "selected_action": action,
                "selected_action_idx": action_to_index(action),
                "selected_candidate_id": selected["candidate_id"],
                "selected_utterance": selected["utterance"],
                "candidate_pool": candidates,
                "candidate_pool_hash": candidate_pool_hash,
                "candidate_policy_scores": candidate_scores,
                "candidate_action_probabilities": [
                    float(probabilities[action_to_index([item["role"], item["symbol"]])].item())
                    for item in candidates
                ],
                "policy_argmax_action": index_to_action(int(logits.argmax().item())),
                "raw_end_logit": raw_end,
                "adjusted_end_logit": adjusted_end,
                "end_suppressed": end_suppressed,
            }
        )

    config = {
        "protocol": "fixed_context_shared_candidate_pool",
        "selector": "la_iql_action_policy",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "max_length": max_length,
        "max_new_tokens": max_new_tokens,
        "rationale_temperature": 0.0,
        "policy_text_window": inference_rd.POLICY_TEXT_WINDOW,
        "policy_action_window": inference_rd.POLICY_ACTION_WINDOW,
        "tie_break": "highest_policy_score_then_lowest_candidate_id",
        "seed": seed,
        "candidate_pool_artifact": str(pool_path),
        "candidate_pool_artifact_sha256": file_sha256(pool_path),
    }
    return {
        "lesson_id": artifact.get("lesson_id", pool_path.stem),
        "meta": artifact.get("meta", {}),
        "system_id": system_id,
        "model_seed": seed,
        "generation_seed": seed,
        "text": [],
        "actions": [record["selected_action"] for record in records],
        "rationales": rationales,
        "turn_records": records,
        "ended_by": "fixed_contexts",
        "steps": len(records),
        "config": config,
        "config_hash": json_hash(config),
    }


def run(args: argparse.Namespace) -> None:
    if args.max_length < 2 or args.max_new_tokens <= 0:
        raise ValueError("max lengths must be positive and --max-length must be at least 2")
    validate_checkpoint_data_provenance(args.checkpoint)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    inference_rd.CHECKPOINT = args.checkpoint
    inference_rd.MAX_LENGTH = args.max_length
    inference_rd.MAX_NEW_TOKENS = args.max_new_tokens
    inference_rd.RATIONALE_TEMPERATURE = 0.0
    inference_rd.POLICY_TEXT_WINDOW = args.policy_text_window
    inference_rd.POLICY_ACTION_WINDOW = args.policy_action_window
    inference_rd.LOCAL_ONLY = args.local_only
    inference_rd.TRUST_REMOTE_CODE = args.trust_remote_code
    model, tokenizer = inference_rd.load_rd_model(args.checkpoint, device)
    model.eval()
    checkpoint_hash = checkpoint_sha256(args.checkpoint)

    pool_paths = sorted(args.candidate_pool_dir.glob("*.json"))
    if args.limit_lessons is not None:
        pool_paths = pool_paths[: args.limit_lessons]
    if not pool_paths:
        raise FileNotFoundError(f"no frozen candidate pools in {args.candidate_pool_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed = skipped = 0
    for pool_path in tqdm(pool_paths, desc=args.system_id, unit="lesson"):
        output_path = args.output_dir / pool_path.name
        if output_path.is_file() and not args.overwrite:
            skipped += 1
            continue
        artifact = json.loads(pool_path.read_text(encoding="utf-8"))
        result = rerank_artifact(
            artifact,
            pool_path=pool_path,
            model=model,
            tokenizer=tokenizer,
            device=device,
            checkpoint=args.checkpoint,
            checkpoint_hash=checkpoint_hash,
            seed=args.seed,
            max_length=args.max_length,
            max_new_tokens=args.max_new_tokens,
            system_id=args.system_id,
        )
        save_json_atomic(output_path, result)
        completed += 1
    print(f"completed={completed} skipped={skipped} output={args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-pool-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sft_stage3_3/final"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--system-id", default="la_iql_frozen")
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--policy-text-window", type=int, default=2)
    parser.add_argument("--policy-action-window", type=int, default=2)
    parser.add_argument("--device")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit-lessons", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
