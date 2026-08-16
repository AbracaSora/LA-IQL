from __future__ import annotations

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluation import evaluate_g4_v2 as g4


def trajectory(system: str, seed: int, states: list[dict], utterances: list[str]) -> dict:
    return {
        "lesson_id": 1001,
        "system_id": system,
        "generation_seed": seed,
        "turn_records": [
            {
                "turn_id": index + 1,
                "state": state,
                "selected_action": ["老师", "Gu"],
                "selected_utterance": utterance,
            }
            for index, (state, utterance) in enumerate(zip(states, utterances))
        ],
    }


def write_run(root: Path, system: str, seed: int, payload: dict) -> Path:
    directory = root / system / f"seed{seed}"
    directory.mkdir(parents=True)
    (directory / "1001.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return directory


class PrepareTests(unittest.TestCase):
    def test_only_exact_state_intersection_is_paired_and_blinded(self) -> None:
        shared = {"text": ["老师：请观察。", "学生：我看到了。"], "action_history": []}
        divergent_a = {"text": ["老师：A 路径"], "action_history": []}
        divergent_b = {"text": ["老师：B 路径"], "action_history": []}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = write_run(
                root,
                "la_iql",
                42,
                trajectory("la_iql", 42, [shared, divergent_a], ["先比较异同。", "A"]),
            )
            baseline = write_run(
                root,
                "sft_bc",
                42,
                trajectory("sft_bc", 42, [shared, divergent_b], ["请继续观察。", "B"]),
            )
            output = root / "out"
            args = argparse.Namespace(
                source=[f"la_iql@42={target}", f"sft_bc@42={baseline}"],
                target_system="la_iql",
                baseline_system=["sft_bc"],
                output_dir=output,
                sample_seed=9,
                max_pairs_per_comparison=0,
                min_shared_states=1,
                max_context_chars=12000,
            )
            g4.prepare(args)
            pairs = g4.read_jsonl(output / "blinded_pairs.jsonl")
            responses = g4.read_jsonl(output / "blinded_responses.jsonl")
            self.assertEqual(len(pairs), 1)
            self.assertEqual(len(responses), 2)
            self.assertNotIn("system", responses[0])
            self.assertEqual(pairs[0]["state_hash"], g4.state_fingerprint(shared))

    def test_prepare_fails_when_no_shared_state_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = write_run(
                root,
                "la_iql",
                42,
                trajectory("la_iql", 42, [{"text": ["A"]}], ["A"]),
            )
            baseline = write_run(
                root,
                "sft_bc",
                42,
                trajectory("sft_bc", 42, [{"text": ["B"]}], ["B"]),
            )
            args = argparse.Namespace(
                source=[f"la_iql@42={target}", f"sft_bc@42={baseline}"],
                target_system="la_iql",
                baseline_system=["sft_bc"],
                output_dir=root / "out",
                sample_seed=9,
                max_pairs_per_comparison=0,
                min_shared_states=1,
                max_context_chars=12000,
            )
            with self.assertRaisesRegex(RuntimeError, "insufficient exactly matched states"):
                g4.prepare(args)

    def test_diagnostics_detect_repetition_and_role_conflict(self) -> None:
        state = {"text": ["老师：请说明理由。"], "action_history": []}
        record = g4.ResponseRecord(
            response_id="R-1",
            source="x@42",
            system="x",
            seed=42,
            lesson_id="1",
            turn_id=1,
            state_hash=g4.state_fingerprint(state),
            state=state,
            role="老师",
            action_symbol="Gu",
            action_name="指导",
            utterance="学生：请说明理由。",
            topic="",
        )
        row = g4.automatic_diagnostics(record)
        self.assertTrue(row["explicit_role_conflict"])
        self.assertFalse(row["exact_same_role_repetition"])


class JudgeTests(unittest.TestCase):
    def pair(self) -> g4.PairRecord:
        return g4.PairRecord(
            pair_id="P-1",
            comparison="la_iql__vs__sft_bc",
            target_system="la_iql",
            baseline_system="sft_bc",
            seed=42,
            lesson_id="1",
            state_hash="state",
            target_response_id="R-target",
            baseline_response_id="R-base",
        )

    def test_repetitions_guarantee_position_swap(self) -> None:
        pair = self.pair()
        first = g4.displayed_order(pair, 0, 7)
        second = g4.displayed_order(pair, 1, 7)
        self.assertEqual(first, tuple(reversed(second)))

    def test_judgment_validation_rejects_out_of_range_score(self) -> None:
        side = {field: 4 for field in g4.SCORE_FIELDS}
        side.update({"critical_flags": [], "rationale": "ok"})
        value = {"a": dict(side), "b": dict(side), "preference": "tie", "confidence": 0.5}
        g4.validate_judgment(value)
        value["a"]["overall"] = 6
        with self.assertRaisesRegex(ValueError, "integer in"):
            g4.validate_judgment(value)

    def test_normalization_removes_display_order(self) -> None:
        pair = self.pair()
        side_high = {field: 5 for field in g4.SCORE_FIELDS}
        side_high.update({"critical_flags": [], "rationale": "good"})
        side_low = {field: 2 for field in g4.SCORE_FIELDS}
        side_low.update({"critical_flags": [], "rationale": "weak"})
        rows = [
            {
                "pair_id": pair.pair_id,
                "repetition": 0,
                "display_a_response_id": pair.baseline_response_id,
                "display_b_response_id": pair.target_response_id,
                "judgment": {
                    "a": side_low,
                    "b": side_high,
                    "preference": "B",
                    "confidence": 0.9,
                },
            }
        ]
        normalized, _ = g4.normalize_llm_rows({pair.pair_id: pair}, rows)
        self.assertEqual(normalized[0]["overall_difference"], 3)
        self.assertEqual(normalized[0]["preference"], "target")

    def test_run_judge_is_resumable_with_position_swaps(self) -> None:
        class FakeResponse:
            id = "fake-request"

            def __init__(self, content: str) -> None:
                self.choices = [
                    type("Choice", (), {"message": type("Message", (), {"content": content})()})()
                ]

        class FakeCompletions:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                side = {field: 4 for field in g4.SCORE_FIELDS}
                side.update({"critical_flags": [], "rationale": "ok"})
                return FakeResponse(
                    json.dumps(
                        {"a": side, "b": side, "preference": "tie", "confidence": 0.8},
                        ensure_ascii=False,
                    )
                )

        class FakeClient:
            def __init__(self) -> None:
                self.chat = type("Chat", (), {})()
                self.chat.completions = FakeCompletions()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pair = self.pair()
            g4.write_json(
                root / "evaluation_config.json",
                {"rubric_sha256": "rubric", "prepared_fingerprint": "prepared"},
            )
            common = {
                "lesson_id": "1",
                "context": "老师：请观察。",
                "topic": "",
                "speaker_role": "老师",
                "selected_action_symbol": "Gu",
                "selected_action_name": "指导",
            }
            g4.write_jsonl(
                root / "blinded_responses.jsonl",
                [
                    {"response_id": "R-target", "utterance": "先比较。", **common},
                    {"response_id": "R-base", "utterance": "请观察。", **common},
                ],
            )
            g4.write_jsonl(root / "blinded_pairs.jsonl", [g4.asdict(pair)])
            args = argparse.Namespace(
                evaluation_dir=root,
                model="fake-model",
                api_key_env="UNUSED",
                base_url_env="UNUSED",
                base_url=None,
                temperature=0.0,
                judge_seed=7,
                send_seed=False,
                repetitions=2,
                max_retries=0,
                timeout=1.0,
                max_tokens=1200,
                max_calls=0,
                workers=2,
                no_response_format=False,
            )
            client = FakeClient()
            g4.run_judge(args, client=client)
            self.assertEqual(len(client.chat.completions.calls), 2)
            summary_args = argparse.Namespace(
                evaluation_dir=root,
                human_ratings=None,
                judge_fingerprint=None,
                expected_repetitions=0,
                min_human_raters=2,
                min_triple_rated_fraction=0.2,
                allow_incomplete=False,
                bootstrap_samples=100,
                bootstrap_seed=7,
            )
            g4.summarize(summary_args)
            summary = json.loads((root / "g4_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["llm_judge"]["complete_pairs"], 1)
            judgments = g4.read_jsonl(root / "llm_judgments.jsonl")
            self.assertEqual(len(judgments), 2)
            self.assertEqual(
                judgments[0]["display_a_response_id"],
                judgments[1]["display_b_response_id"],
            )
            g4.run_judge(args, client=client)
            self.assertEqual(len(client.chat.completions.calls), 2)


class SummaryTests(unittest.TestCase):
    def test_holm_adjustment_is_monotone_in_sorted_order(self) -> None:
        adjusted = g4.holm_adjust({"a": 0.01, "b": 0.03, "c": 0.5})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["b"], 0.06)
        self.assertAlmostEqual(adjusted["c"], 0.5)

    def test_human_summary_and_calibration(self) -> None:
        pair = JudgeTests().pair()
        ratings = [
            {"response_id": "R-target", "evaluator_id": "e1", **{f: 5 for f in g4.SCORE_FIELDS}},
            {"response_id": "R-target", "evaluator_id": "e2", **{f: 4 for f in g4.SCORE_FIELDS}},
            {"response_id": "R-base", "evaluator_id": "e1", **{f: 3 for f in g4.SCORE_FIELDS}},
            {"response_id": "R-base", "evaluator_id": "e2", **{f: 3 for f in g4.SCORE_FIELDS}},
        ]
        rows, means, alpha = g4.human_pair_rows({pair.pair_id: pair}, ratings)
        self.assertEqual(rows[0]["overall_difference"], 1.5)
        self.assertIsNotNone(alpha)
        calibration = g4.calibration_report(means, {"R-target": [5.0], "R-base": [3.0]})
        self.assertEqual(calibration["shared_response_count"], 2)
        self.assertEqual(calibration["spearman"], 1.0)

    def test_human_csv_rejects_duplicate_evaluator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ratings.csv"
            fields = ["response_id", "evaluator_id", *g4.SCORE_FIELDS]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                row = {"response_id": "R", "evaluator_id": "e", **{f: 4 for f in g4.SCORE_FIELDS}}
                writer.writerow(row)
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                g4.read_human_ratings(path)


if __name__ == "__main__":
    unittest.main()
