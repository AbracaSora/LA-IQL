import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from baselines.g1_baselines import (
    FROZEN_POOL_SCHEMA_VERSION,
    RolloutConfig,
    build_parser,
    candidate_mean_log_likelihood,
    extract_fixed_states,
    generate_candidate_pool,
    json_hash,
    rerank_candidates_by_likelihood,
    rerank_frozen_lm_candidates,
    rollout_one,
    validate_candidate_pool,
)


def candidate(candidate_id: int, utterance: str, symbol: str = "An") -> dict:
    return {
        "candidate_id": candidate_id,
        "role": "学生",
        "symbol": symbol,
        "utterance": utterance,
    }


class CharacterTokenizer:
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=False):
        del add_special_tokens
        return {"input_ids": [2 + ord(char) % 120 for char in text]}


class UniformModel:
    def __init__(self):
        self.last_ids = None

    def __call__(self, *, input_ids, attention_mask):
        del attention_mask
        self.last_ids = input_ids.detach().cpu().tolist()[0]
        return SimpleNamespace(logits=torch.zeros((1, input_ids.size(1), 128)))


class LmLikelihoodRerankTests(unittest.TestCase):
    def test_pool_validation_rejects_duplicate_content(self):
        with self.assertRaisesRegex(ValueError, "duplicate candidate content"):
            validate_candidate_pool([candidate(0, "同一句"), candidate(1, "同 一 句")])

    def test_reranker_selects_highest_score_from_same_pool(self):
        pool = [candidate(0, "候选甲"), candidate(1, "候选乙", symbol="Ipk")]
        with patch(
            "baselines.g1_baselines.candidate_mean_log_likelihood",
            side_effect=[-2.0, -1.0],
        ):
            selected, scores = rerank_candidates_by_likelihood(
                object(), object(), {"text": []}, pool, torch.device("cpu"), 32
            )
        self.assertEqual(selected["candidate_id"], 1)
        self.assertEqual(scores, [-2.0, -1.0])

    def test_likelihood_truncation_preserves_completion_tokens(self):
        tokenizer = CharacterTokenizer()
        model = UniformModel()
        state = {"text": ["教师：" + "很长的上下文" * 50], "action_history": []}
        item = candidate(0, "短回答")
        completion = json.dumps(
            {"role": item["role"], "symbol": item["symbol"], "utterance": item["utterance"]},
            ensure_ascii=False,
        )
        completion_ids = tokenizer(completion)["input_ids"]
        score = candidate_mean_log_likelihood(
            model, tokenizer, state, item, torch.device("cpu"), max_length=128
        )
        self.assertTrue(math.isfinite(score))
        self.assertEqual(model.last_ids[-len(completion_ids) :], completion_ids)
        self.assertLessEqual(len(model.last_ids), 128)

    def test_extract_fixed_states_deduplicates_and_spreads_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "7_lesson.json"
            states = [{"text": [str(index)], "action_history": []} for index in range(5)]
            path.write_text(
                json.dumps(
                    {
                        "lesson_id": 7,
                        "meta": {"name": "测试课"},
                        "turn_records": [
                            {"turn_id": 1, "state": states[0]},
                            {"turn_id": 2, "state": states[0]},
                            *[
                                {"turn_id": index + 2, "state": state}
                                for index, state in enumerate(states[1:], start=1)
                            ],
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            lesson_id, meta, records = extract_fixed_states(path, max_states=3)
        self.assertEqual(lesson_id, "7")
        self.assertEqual(meta["name"], "测试课")
        self.assertEqual([record["state"]["text"][0] for record in records], ["0", "2", "4"])

    def test_frozen_rerank_preserves_pool_and_emits_g4_trajectory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool_dir = root / "pools"
            output_dir = root / "outputs"
            pool_dir.mkdir()
            state = {"text": ["教师：请回答。"], "action_history": []}
            teacher_candidate = candidate(1, "回答乙", symbol="Ipk")
            teacher_candidate["role"] = "老师"
            pool = [candidate(0, "回答甲"), teacher_candidate]
            artifact = {
                "schema_version": FROZEN_POOL_SCHEMA_VERSION,
                "lesson_id": "7",
                "meta": {"name": "测试课"},
                "generation_seed": 42,
                "generator_config": {"candidates_per_role": 1},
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
            artifact["generator_config_hash"] = json_hash(artifact["generator_config"])
            pool_path = pool_dir / "7.json"
            pool_path.write_text(json.dumps(artifact, ensure_ascii=False), encoding="utf-8")
            args = SimpleNamespace(
                max_length=64,
                seed=42,
                scorer_model="fake",
                device="cpu",
                trust_remote_code=False,
                local_only=True,
                candidate_pool_dir=pool_dir,
                output_dir=output_dir,
                limit_lessons=None,
                overwrite=False,
                system_id="lm_likelihood_rerank_frozen",
            )
            with (
                patch("baselines.g1_baselines.load_causal_lm_scorer", return_value=(object(), object(), torch.device("cpu"))),
                patch(
                    "baselines.g1_baselines.rerank_candidates_by_likelihood",
                    return_value=(pool[1], [-2.0, -1.0]),
                ),
            ):
                rerank_frozen_lm_candidates(args)
            result = json.loads((output_dir / "7.json").read_text(encoding="utf-8"))
        self.assertEqual(result["system_id"], "lm_likelihood_rerank_frozen")
        self.assertEqual(result["generation_seed"], 42)
        self.assertEqual(result["turn_records"][0]["selected_candidate_id"], 1)
        self.assertEqual(result["turn_records"][0]["candidate_pool"], pool)

    def test_generation_retries_until_exact_candidates_per_role(self):
        student_valid = {
            "candidates": [
                {"symbol": "An", "utterance": "学生一"},
                {"symbol": "Ipk", "utterance": "学生二"},
            ]
        }
        teacher_valid = {
            "candidates": [
                {"symbol": "Gu", "utterance": "教师一"},
                {"symbol": "Ipi", "utterance": "教师二"},
            ]
        }
        with patch(
            "baselines.g1_baselines.call_json",
            side_effect=[
                {"candidates": [{"symbol": "An", "utterance": "不足"}]},
                student_valid,
                teacher_valid,
            ],
        ) as request:
            pool = generate_candidate_pool(
                object(),
                api_model="fake",
                state={"text": [], "action_history": []},
                meta={},
                count_per_role=2,
                temperature=0.0,
                retries=3,
                seed=42,
            )
        self.assertEqual(request.call_count, 3)
        self.assertEqual(len(pool), 4)
        self.assertEqual([item["role"] for item in pool].count("学生"), 2)
        self.assertEqual([item["role"] for item in pool].count("老师"), 2)

    def test_dynamic_rollout_regenerates_pool_after_selected_utterance(self):
        first_pool = [candidate(0, "第一轮回答")]
        second_pool = [candidate(0, "第二轮回答", symbol="Ipk")]
        config = RolloutConfig(
            system_id="lm_likelihood_rerank",
            api_model="fake-api",
            max_steps=2,
            min_end_step=3,
            temperature=0.0,
            text_window=30,
            action_window=5,
            seed=42,
            scorer_model="fake-scorer",
        )
        with (
            patch(
                "baselines.g1_baselines.generate_candidate_pool",
                side_effect=[first_pool, second_pool],
            ) as generate,
            patch(
                "baselines.g1_baselines.rerank_candidates_by_likelihood",
                side_effect=[(first_pool[0], [-1.0]), (second_pool[0], [-1.0])],
            ),
        ):
            result = rollout_one(
                lesson_info={"lesson_id": "7", "meta": {}, "expert_steps": 2},
                initial_state={"text": ["教师：开始"], "action_history": []},
                config=config,
                client=object(),
                retries=1,
                device=torch.device("cpu"),
                scorer_model=object(),
                scorer_tokenizer=object(),
            )
        self.assertEqual(generate.call_count, 2)
        second_state = generate.call_args_list[1].kwargs["state"]
        self.assertIn("第一轮回答", second_state["text"][-1])
        self.assertEqual(result["turn_records"][1]["candidate_pool"], second_pool)

    def test_cli_exposes_both_protocols(self):
        parser = build_parser()
        dynamic = parser.parse_args(["rollout-lm-rerank"])
        frozen = parser.parse_args(
            ["rerank-lm-frozen", "--candidate-pool-dir", "pools"]
        )
        self.assertEqual(dynamic.command, "rollout-lm-rerank")
        self.assertEqual(frozen.command, "rerank-lm-frozen")


if __name__ == "__main__":
    unittest.main()
