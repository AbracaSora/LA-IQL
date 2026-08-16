import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from baselines.audit_shared_candidate_comparison import audit
from baselines.g1_baselines import FROZEN_POOL_SCHEMA_VERSION, json_hash
from baselines.laiql_frozen_rerank import rerank_artifact, select_candidate_from_policy
from iqlearning.actions import action_to_index


def frozen_fixture():
    state = {"text": ["教师：请回答。"], "action_history": []}
    pool = [
        {"candidate_id": 0, "role": "学生", "symbol": "An", "utterance": "学生回答"},
        {"candidate_id": 1, "role": "老师", "symbol": "Gu", "utterance": "教师引导"},
    ]
    config = {"candidates_per_role": 1}
    artifact = {
        "schema_version": FROZEN_POOL_SCHEMA_VERSION,
        "lesson_id": "7",
        "meta": {"name": "测试课"},
        "generation_seed": 42,
        "generator_config": config,
        "generator_config_hash": json_hash(config),
        "frozen_contract": {
            "path": "contract.json",
            "sha256": "c" * 64,
            "schema_version": "test-contract-v1",
        },
        "state_records": [
            {
                "turn_id": 3,
                "state": state,
                "state_hash": json_hash(state),
                "candidate_pool": pool,
                "candidate_pool_hash": json_hash(pool),
            }
        ],
    }
    return artifact, state, pool


class SharedCandidateRerankTests(unittest.TestCase):
    def test_laiql_selects_candidate_by_action_score(self):
        _, _, pool = frozen_fixture()
        logits = torch.zeros(31)
        logits[action_to_index(["学生", "An"])] = 1.0
        logits[action_to_index(["老师", "Gu"])] = 3.0
        selected, scores = select_candidate_from_policy(pool, logits)
        self.assertEqual(selected["candidate_id"], 1)
        self.assertEqual(scores, [1.0, 3.0])

    def test_laiql_output_preserves_frozen_pool(self):
        artifact, _, pool = frozen_fixture()
        logits = torch.zeros(31)
        logits[action_to_index(["老师", "Gu"])] = 3.0
        with (
            patch(
                "baselines.laiql_frozen_rerank.inference_rd.score_actions",
                return_value=(logits, -1.0, -2.0, True, "测试依据", True),
            ),
            patch(
                "baselines.laiql_frozen_rerank.file_sha256",
                return_value="a" * 64,
            ),
        ):
            result = rerank_artifact(
                artifact,
                pool_path=Path("pool.json"),
                model=object(),
                tokenizer=object(),
                device=torch.device("cpu"),
                checkpoint=Path("checkpoint"),
                checkpoint_hash="b" * 64,
                seed=42,
                max_length=512,
                max_new_tokens=32,
                system_id="la_iql_frozen",
            )
        record = result["turn_records"][0]
        self.assertEqual(record["selected_candidate_id"], 1)
        self.assertEqual(record["candidate_pool"], pool)
        self.assertEqual(record["candidate_pool_hash"], json_hash(pool))

    def test_audit_accepts_identical_pools_and_rejects_tampering(self):
        artifact, state, pool = frozen_fixture()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool_dir, lm_dir, laiql_dir = root / "pool", root / "lm", root / "laiql"
            for directory in (pool_dir, lm_dir, laiql_dir):
                directory.mkdir()
            (pool_dir / "7.json").write_text(json.dumps(artifact, ensure_ascii=False), encoding="utf-8")

            def trajectory(system, selected):
                item = pool[selected]
                return {
                    "lesson_id": "7",
                    "system_id": system,
                    "generation_seed": 42,
                    "turn_records": [
                        {
                            "turn_id": 3,
                            "state": state,
                            "state_hash": json_hash(state),
                            "selected_action": [item["role"], item["symbol"]],
                            "selected_candidate_id": item["candidate_id"],
                            "selected_utterance": item["utterance"],
                            "candidate_pool": pool,
                            "candidate_pool_hash": json_hash(pool),
                        }
                    ],
                }

            lm_path = lm_dir / "7.json"
            laiql_path = laiql_dir / "7.json"
            lm_path.write_text(
                json.dumps(trajectory("lm_likelihood_rerank_frozen", 0), ensure_ascii=False),
                encoding="utf-8",
            )
            laiql_path.write_text(
                json.dumps(trajectory("la_iql_frozen", 1), ensure_ascii=False),
                encoding="utf-8",
            )
            report = audit(
                pool_dir=pool_dir,
                lm_dir=lm_dir,
                laiql_dir=laiql_dir,
                seed=42,
                expected_lessons=1,
                expected_states_per_lesson=1,
                expected_per_role=1,
            )
            self.assertEqual(report["pair_count"], 1)

            tampered = trajectory("la_iql_frozen", 1)
            tampered["turn_records"][0]["candidate_pool"][0]["utterance"] = "被篡改"
            laiql_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "candidate pool hash mismatch"):
                audit(
                    pool_dir=pool_dir,
                    lm_dir=lm_dir,
                    laiql_dir=laiql_dir,
                    seed=42,
                    expected_lessons=1,
                    expected_states_per_lesson=1,
                    expected_per_role=1,
                )


if __name__ == "__main__":
    unittest.main()
