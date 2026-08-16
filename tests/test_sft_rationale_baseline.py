from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from baselines import sft_rationale_baseline as baseline
from scripts.inference import inference_rd
from scripts.training import sft


class MatchedSftRationaleConfigTests(unittest.TestCase):
    def test_three_stage_schedule_is_matched_but_removes_proposed_objectives(self) -> None:
        configs = baseline.build_stage_configs(42, device="cuda", local_only=True)
        self.assertEqual(set(configs), {1, 2, 3})
        self.assertEqual(sum(config.epochs for config in configs.values()), 6)

        for stage, config in configs.items():
            reference = sft.get_stage_config(stage)
            self.assertEqual(config.model, reference.model)
            self.assertEqual(config.train_backbone, reference.train_backbone)
            self.assertEqual(config.epochs, reference.epochs)
            self.assertEqual(config.lr, reference.lr)
            self.assertEqual(config.policy_loss_weight, reference.policy_loss_weight)
            self.assertEqual(
                config.lm_action_class_loss_weight,
                reference.lm_action_class_loss_weight,
            )
            self.assertEqual(config.consistency_loss_weight, 0.0)
            self.assertEqual(config.td_loss_weight, 0.0)
            self.assertEqual(config.policy_teacher_ratio, 1.0)
            self.assertEqual(config.policy_self_gen_ratio, 0.0)
            self.assertEqual(config.recovery_loss_weight, 0.0)
            self.assertEqual(config.validation_data_dir, baseline.VALIDATION_DATA_DIR)
            self.assertEqual(config.val_ratio, 0.0)
            self.assertEqual(
                config.batch_size * config.gradient_accumulation_steps,
                4,
            )

    def test_static_contract_identifies_strong_baseline_not_td_ablation(self) -> None:
        contract = baseline.load_frozen_contract()
        self.assertEqual(contract["display_name"], baseline.DISPLAY_NAME)
        self.assertIn("not a w/o TD single-factor ablation", contract["non_claims"])
        self.assertIn("FLOPs", contract["budget_scope"])

    def test_frozen_data_split_is_lesson_disjoint(self) -> None:
        evidence = baseline.analyze_data_contract()
        self.assertEqual(evidence["lesson_overlap"], [])
        self.assertEqual(
            {name: row["lesson_count"] for name, row in evidence["splits"].items()},
            {"train": 35, "validation": 5, "test": 10},
        )
        self.assertGreater(evidence["splits"]["train"]["eligible_sample_count"], 0)

    def test_stage_config_rejects_random_and_explicit_validation_together(self) -> None:
        config = baseline.build_stage_configs(42)[1]
        with self.assertRaisesRegex(ValueError, "val_ratio"):
            sft.validate_stage_config(
                config.__class__(**{**config.__dict__, "val_ratio": 0.1})
            )

    def test_preflight_writes_ready_report_without_loading_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(baseline, "CHECKPOINT_PARENT", root / "checkpoints"),
                patch.object(baseline, "PREFLIGHT_DIR", root / "preflight"),
            ):
                report = baseline.preflight(
                    42,
                    device=None,
                    local_only=True,
                    require_cuda=False,
                    check_model=False,
                )
            self.assertTrue(report["ready"])
            self.assertEqual(report["output_status"], {"1": "ready", "2": "ready", "3": "ready"})
            self.assertTrue((root / "preflight" / "preflight_seed42.json").is_file())

    def test_comparator_guard_rejects_legacy_or_missing_laiql_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(baseline, "MATCHED_LAIQL_CHECKPOINT_PARENT", Path(tmp)):
                with self.assertRaisesRegex(FileNotFoundError, "matched LA-IQL marker"):
                    baseline.validate_matched_laiql_comparator()

    def test_checkpoint_chain_is_isolated_from_laiql(self) -> None:
        configs = baseline.build_stage_configs(43)
        self.assertIsNone(configs[1].init_checkpoint)
        self.assertEqual(configs[2].init_checkpoint, configs[1].output_dir / "final")
        self.assertEqual(configs[3].init_checkpoint, configs[2].output_dir / "final")
        for config in configs.values():
            self.assertIn("sft_rationale_seed43", str(config.output_dir))
            self.assertNotIn("sft_stage", str(config.output_dir))

    def test_nonformal_seed_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "正式 seed"):
            baseline.build_stage_configs(7)

    def test_inference_fingerprint_records_non_q_semantics(self) -> None:
        old = inference_rd.POLICY_SCORE_SEMANTICS
        try:
            inference_rd.POLICY_SCORE_SEMANTICS = "supervised_policy_logit"
            self.assertEqual(
                inference_rd.inference_config_fingerprint()["policy_score_semantics"],
                "supervised_policy_logit",
            )
        finally:
            inference_rd.POLICY_SCORE_SEMANTICS = old


class MatchedSftRationaleAuditTests(unittest.TestCase):
    def test_checkpoint_audit_rejects_forbidden_objective_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_parent = Path(tmp)
            root = checkpoint_parent / "sft_rationale_seed42"
            final = root / "stage3" / "final"
            final.mkdir(parents=True)
            contract_hash = "contract"
            (root / "training_manifest.json").write_text(
                json.dumps(
                    {
                        "contract_sha256": contract_hash,
                        "frozen_contract_sha256": baseline._file_sha256(
                            baseline.ROOT / baseline.CONTRACT_PATH
                        ),
                        "total_epochs": 6,
                        "stages": {"1": {}, "2": {}, "3": {}},
                    }
                ),
                encoding="utf-8",
            )
            for name in ("meta.json", "rationale_dual_head.pt"):
                (final / name).write_text("{}", encoding="utf-8")
            (final / "generation_validation.json").write_text(
                json.dumps({"passed": True}), encoding="utf-8"
            )
            (final / "baseline_meta.json").write_text(
                json.dumps(
                    {
                        "baseline_id": baseline.BASELINE_ID,
                        "seed": 42,
                        "contract_sha256": contract_hash,
                        "objective_contract": {
                            "disabled": ["q_value_reranking_semantics"]
                        },
                    }
                ),
                encoding="utf-8",
            )
            stage_config = dict(baseline.FORBIDDEN_OBJECTIVES)
            stage_config["policy_teacher_ratio"] = 1.0
            stage_meta_path = final / "matched_stage_meta.json"
            stage_meta_path.write_text(
                json.dumps(
                    {
                        "stage": 3,
                        "contract_sha256": contract_hash,
                        "stage_config": stage_config,
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(baseline, "CHECKPOINT_PARENT", checkpoint_parent):
                baseline.validate_final_checkpoint(42)
                stage_config["td_loss_weight"] = 0.1
                stage_meta_path.write_text(
                    json.dumps(
                        {
                            "stage": 3,
                            "contract_sha256": contract_hash,
                            "stage_config": stage_config,
                        }
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(RuntimeError, "td_loss_weight"):
                    baseline.validate_final_checkpoint(42)

    def test_g3_ready_trajectory_passes_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expert_dir = root / "expert"
            trajectory_parent = root / "trajectories"
            artifact_dir = root / "artifacts"
            expert_dir.mkdir()
            (expert_dir / "1001_lesson.json").write_text("{}", encoding="utf-8")
            run_dir = trajectory_parent / "seed42"
            run_dir.mkdir(parents=True)
            trajectory = {
                "lesson_id": 1001,
                "system_id": baseline.BASELINE_ID,
                "model_seed": 42,
                "config": {"policy_score_semantics": "supervised_policy_logit"},
                "turn_records": [
                    {
                        "state": {"text": ["x"], "action_history": []},
                        "rationale": "需要先检查学生理解。",
                        "selected_action": ["老师", "An"],
                        "policy_probabilities": [1.0 / 31] * 31,
                    }
                ],
            }
            (run_dir / "1001_lesson.json").write_text(
                json.dumps(trajectory, ensure_ascii=False),
                encoding="utf-8",
            )

            with (
                patch.object(baseline, "TEST_EXPERT_DIR", expert_dir),
                patch.object(baseline, "TRAJECTORY_PARENT", trajectory_parent),
                patch.object(baseline, "ARTIFACT_DIR", artifact_dir),
                patch.object(baseline, "validate_final_checkpoint", return_value={}),
            ):
                report = baseline.audit_trajectories(42)

            self.assertTrue(report["checkpoint_valid"])
            self.assertTrue(report["g3_eligible"])
            self.assertEqual(report["usable_turns"], 1)
            self.assertTrue((artifact_dir / "audit_seed42.json").is_file())


if __name__ == "__main__":
    unittest.main()
