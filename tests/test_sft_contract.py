from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from scripts.training import sft
from iqlearning.actions import index_to_action, parse_action_text
import iqlearning.data as data_module
from iqlearning.model import RationaleDualHeadLLM
from iqlearning.data import (
    ACTION_END,
    ACTION_START,
    RATIONALE_END,
    RATIONALE_START,
    format_action,
    format_action_space_system,
    format_rationale_target,
    lm_action_class_logits_from_lm_head,
    parse_sft_completion,
)


class SFTOutputContractTests(unittest.TestCase):
    def test_role_symbol_target_is_canonical(self) -> None:
        target = format_rationale_target([["学生", "Pk"]], "因为需要回顾知识。")
        self.assertEqual(
            target,
            "<Rationale>因为需要回顾知识。</Rationale><Action>学生:Pk</Action>",
        )
        self.assertEqual(parse_sft_completion(target), ("因为需要回顾知识。", ["学生", "Pk"]))

    def test_end_target_is_canonical(self) -> None:
        target = format_rationale_target([["END"]], "任务已经完成。")
        self.assertEqual(target, "<Rationale>任务已经完成。</Rationale><Action>END</Action>")
        self.assertEqual(parse_sft_completion(target), ("任务已经完成。", ["END"]))

    def test_parser_rejects_noncanonical_or_extra_output(self) -> None:
        invalid = (
            "前缀<Rationale>理由</Rationale><Action>学生:Pk</Action>",
            "<Rationale></Rationale><Action>学生:Pk</Action>",
            "<Rationale>理由</Rationale> <Action>学生:Pk</Action>",
            "<Rationale>理由</Rationale><Action>学生:基础知识类回应</Action>",
            "<Rationale>理由</Rationale><Action>学生:UNKNOWN</Action>",
        )
        for text in invalid:
            with self.subTest(text=text):
                self.assertIsNone(parse_sft_completion(text))

    def test_action_parser_keeps_backward_compatibility(self) -> None:
        self.assertEqual(parse_action_text("学生:Pk"), ["学生", "Pk"])
        self.assertEqual(parse_action_text("学生:基础知识类回应"), ["学生", "Pk"])
        self.assertEqual(parse_action_text("END"), ["END"])

    def test_prompt_states_exact_contract(self) -> None:
        system = format_action_space_system()
        self.assertIn("<Rationale>解释文本</Rationale><Action>角色:符号</Action>", system)
        self.assertIn("学生:Pk", system)


class StageConfigTests(unittest.TestCase):
    def test_all_stage_changes_are_profile_driven(self) -> None:
        stage1 = sft.get_stage_config(1)
        stage2 = sft.get_stage_config(2)
        stage3 = sft.get_stage_config(3)
        stage4 = sft.get_stage_config(4)

        self.assertIsNone(stage1.init_checkpoint)
        self.assertEqual(stage2.init_checkpoint, stage1.output_dir / "final")
        self.assertEqual(stage3.init_checkpoint, stage2.output_dir / "final")
        self.assertEqual(stage4.init_checkpoint, stage3.output_dir / "final")
        self.assertEqual(stage4.output_dir, Path("checkpoints/sft_stage4_closure"))

    def test_stage1_is_format_focused_and_updates_backbone(self) -> None:
        stage1 = sft.get_stage_config(1)
        self.assertEqual(stage1.train_backbone, "lora")
        self.assertGreater(stage1.lm_action_class_loss_weight, 0)
        self.assertGreater(stage1.action_token_loss_weight, 1)
        self.assertGreater(stage1.structure_token_loss_weight, 1)
        self.assertGreater(stage1.rationale_end_token_loss_weight, 1)
        self.assertGreater(stage1.action_boundary_token_loss_weight, 1)

    def test_all_stages_use_memory_safe_micro_batch_with_matched_effective_batch(self) -> None:
        for stage in sft.STAGE_CONFIGS.values():
            self.assertEqual(stage.batch_size, 1)
            self.assertEqual(stage.gradient_accumulation_steps, 4)
            self.assertEqual(stage.batch_size * stage.gradient_accumulation_steps, 4)

    def test_stage_profiles_are_immutable_and_unknown_stage_fails(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sft.get_stage_config(1).lr = 0.0
        with self.assertRaisesRegex(ValueError, "支持的 stage"):
            sft.get_stage_config(999)

    def test_format_action_uses_raw_symbol(self) -> None:
        self.assertEqual(format_action([["老师", "An"]]), "老师:An")

    def test_self_generation_is_progressively_introduced(self) -> None:
        self.assertEqual(sft.get_stage_config(1).policy_self_gen_ratio, 0.0)
        self.assertEqual(sft.get_stage_config(2).policy_self_gen_ratio, 0.2)
        self.assertEqual(sft.get_stage_config(3).policy_self_gen_ratio, 0.4)
        self.assertFalse(sft.get_stage_config(2).policy_gen_detach_backbone)

    def test_every_stage_enables_wrong_prefix_recovery_and_generation_gate(self) -> None:
        for stage in sft.STAGE_CONFIGS.values():
            self.assertGreater(stage.recovery_loss_weight, 0)
            self.assertGreater(stage.recovery_error_token_ratio, 0)
            self.assertGreater(stage.recovery_step_ratio, 0)
            self.assertGreater(stage.generation_eval_samples, 0)
            self.assertGreater(stage.generation_valid_rate_threshold, 0)

    def test_td_is_enabled_only_after_stage2_and_is_scheduled_up(self) -> None:
        stage1 = sft.get_stage_config(1)
        stage2 = sft.get_stage_config(2)
        stage3 = sft.get_stage_config(3)
        stage4 = sft.get_stage_config(4)

        self.assertEqual(stage1.td_loss_weight, 0.0)
        self.assertEqual(stage2.td_loss_weight, 0.0)
        self.assertGreater(stage3.td_loss_weight, 0.0)
        self.assertGreater(stage4.td_loss_weight, stage3.td_loss_weight)
        self.assertTrue(all(stage.td_gamma == 0.99 for stage in sft.STAGE_CONFIGS.values()))


class InverseQTDLossTests(unittest.TestCase):
    def setUp(self) -> None:
        data_module._ACTION_TEMPLATE_TOKEN_IDS = None

    def tearDown(self) -> None:
        data_module._ACTION_TEMPLATE_TOKEN_IDS = None

    def test_loss_matches_paper_equation(self) -> None:
        q_values = torch.tensor([[1.0, 2.0], [3.0, -1.0]], requires_grad=True)
        next_q_values = torch.tensor([[0.5, 1.5], [9.0, 8.0]], requires_grad=True)
        target = torch.tensor([1, 0])
        done = torch.tensor([False, True])

        loss = sft.inverse_q_td_loss(
            q_values,
            next_q_values,
            target,
            done,
            gamma=0.9,
        )
        value = torch.logsumexp(q_values, dim=-1)
        expert_log_policy = torch.log_softmax(q_values, dim=-1).gather(
            1, target[:, None]
        ).squeeze(1)
        next_value = torch.logsumexp(next_q_values, dim=-1)
        expected = torch.stack(
            (
                (value[0] + expert_log_policy[0] - 0.9 * next_value[0]).square(),
                (value[1] + expert_log_policy[1]).square(),
            )
        ).mean()

        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertIsNotNone(q_values.grad)
        self.assertIsNotNone(next_q_values.grad)
        self.assertTrue(torch.equal(next_q_values.grad[1], torch.zeros(2)))

    def test_invalid_transition_is_excluded_without_dropping_sft_sample(self) -> None:
        q_values = torch.tensor([[2.0, 0.0], [100.0, -100.0]], requires_grad=True)
        next_q_values = torch.tensor([[1.0, 0.0], [-100.0, 100.0]], requires_grad=True)
        loss = sft.inverse_q_td_loss(
            q_values,
            next_q_values,
            torch.tensor([0, 0]),
            torch.tensor([False, False]),
            gamma=0.99,
            valid=torch.tensor([True, False]),
        )
        expected = (q_values[0, 0] - 0.99 * torch.logsumexp(next_q_values[0], dim=-1)).square()
        self.assertTrue(torch.allclose(loss, expected))

    def test_stage3_combined_loss_includes_weighted_td_term(self) -> None:
        tokenizer = _ActionTokenizer()
        target = torch.tensor([1])
        action_token = tokenizer.action_to_id[format_action([index_to_action(1)])]
        input_ids = torch.tensor([[99, 0, 5, 1, 2, action_token, 3, 4]])
        labels = torch.tensor([[-100, 0, 5, 1, 2, action_token, 3, 4]])
        lm_logits = torch.zeros((1, input_ids.size(1), 128), requires_grad=True)
        policy_logits = torch.zeros((1, 31), requires_grad=True)
        next_policy_logits = torch.ones((1, 31), requires_grad=True)

        result = sft.combined_loss(
            lm_logits,
            policy_logits,
            labels,
            target,
            input_ids,
            tokenizer=tokenizer,
            config=sft.get_stage_config(3),
            next_policy_logits=next_policy_logits,
            done=torch.tensor([False]),
            td_valid=torch.tensor([True]),
        )
        total, lm, policy, lm_action, consistency, td, *_ = result
        expected = (
            lm
            + sft.get_stage_config(3).policy_loss_weight * policy
            + sft.get_stage_config(3).lm_action_class_loss_weight * lm_action
            + sft.get_stage_config(3).consistency_loss_weight * consistency
            + sft.get_stage_config(3).td_loss_weight * td
        )
        self.assertTrue(torch.allclose(total, expected))
        self.assertGreater(float(td.detach()), 0.0)


class SFTTransitionLoadingTests(unittest.TestCase):
    def test_loader_links_next_rationale_and_marks_terminal_without_one(self) -> None:
        first_state = {"text": ["a"], "action_history": []}
        second_state = {"text": ["b"], "action_history": [["学生", "Pk"]]}
        records = [
            {
                "state": first_state,
                "action": [["学生", "Pk"]],
                "next_state": second_state,
                "explanation": "first rationale",
            },
            {
                "state": second_state,
                "action": [["END"]],
                "next_state": second_state,
                "explanation": "terminal rationale",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lesson.json"
            path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            samples = data_module.load_sft_samples(Path(tmp))

        self.assertEqual(samples[0]["_next_sft_sample"]["explanation"], "terminal rationale")
        self.assertIsNone(samples[1]["_next_sft_sample"])

    def test_td_fields_are_padded_by_sft_collator(self) -> None:
        def item(length: int, next_length: int, *, done: bool) -> dict[str, torch.Tensor]:
            return {
                "input_ids": torch.arange(length),
                "attention_mask": torch.ones(length, dtype=torch.long),
                "labels": torch.arange(length),
                "rationale_mask": torch.ones(length, dtype=torch.bool),
                "target": torch.tensor(1),
                "next_input_ids": torch.arange(next_length),
                "next_attention_mask": torch.ones(next_length, dtype=torch.long),
                "next_rationale_mask": torch.ones(next_length, dtype=torch.bool),
                "done": torch.tensor(done),
                "td_valid": torch.tensor(True),
            }

        batch = data_module.collate_sft_batch(
            [item(3, 2, done=False), item(2, 4, done=True)],
            pad_token_id=99,
        )
        self.assertEqual(tuple(batch["next_input_ids"].shape), (2, 4))
        self.assertEqual(int(batch["next_input_ids"][0, -1]), 99)
        self.assertFalse(bool(batch["next_rationale_mask"][0, -1]))
        self.assertTrue(torch.equal(batch["done"], torch.tensor([False, True])))


class _ActionTokenizer:
    def __init__(self) -> None:
        self.special_ids = {
            RATIONALE_START: 0,
            RATIONALE_END: 1,
            ACTION_START: 2,
            ACTION_END: 3,
        }
        self.action_to_id = {
            format_action([index_to_action(index)]): 10 + index for index in range(31)
        }
        self.eos_token_id = 4
        self.pad_token_id = 98

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.special_ids[token]

    def __call__(self, text: str, **_: object) -> dict[str, list[int]]:
        return {"input_ids": [self.action_to_id[text]]}

    def decode(self, token_ids: list[int], **_: object) -> str:
        reverse = {value: key for key, value in self.special_ids.items()}
        reverse.update({value: key for key, value in self.action_to_id.items()})
        reverse[5] = "理由"
        return "".join(reverse.get(token_id, f"?{token_id}?") for token_id in token_ids)


class LMActionLegalityLossTests(unittest.TestCase):
    def setUp(self) -> None:
        data_module._ACTION_TEMPLATE_TOKEN_IDS = None

    def tearDown(self) -> None:
        data_module._ACTION_TEMPLATE_TOKEN_IDS = None

    def test_legal_action_class_loss_is_differentiable(self) -> None:
        tokenizer = _ActionTokenizer()
        target_index = 1
        target_token = tokenizer.action_to_id[format_action([index_to_action(target_index)])]
        input_ids = torch.tensor([[99, 0, 5, 1, 2, target_token, 3, 4]])
        labels = torch.tensor([[-100, 0, 5, 1, 2, target_token, 3, 4]])
        logits = torch.zeros((1, input_ids.size(1), 128), requires_grad=True)

        class_logits = lm_action_class_logits_from_lm_head(
            logits,
            input_ids,
            labels,
            action_start_id=2,
            action_end_id=3,
            tokenizer=tokenizer,
        )
        loss = torch.nn.functional.cross_entropy(
            class_logits.float(), torch.tensor([target_index])
        )
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)


class WrongPrefixRecoveryTests(unittest.TestCase):
    def test_model_errors_are_written_back_without_corrupting_boundaries(self) -> None:
        tokenizer = _ActionTokenizer()
        target_token = tokenizer.action_to_id[format_action([["学生", "Pk"]])]
        input_ids = torch.tensor([[99, 0, 5, 1, 2, target_token, 3, 4]])
        labels = torch.tensor([[-100, 0, 5, 1, 2, target_token, 3, 4]])
        rationale_mask = torch.tensor([[False, True, True, True, False, False, False, False]])
        logits = torch.full((1, input_ids.size(1), 128), -10.0)
        logits[0, 1, 6] = 10.0  # 在 rationale token 位置预测了错误 token 6
        logits[0, 4, 7] = 10.0  # 在 Action 内容位置预测了错误 token 7

        corrupted, recovery_labels, count = sft.build_self_error_recovery_inputs(
            logits,
            input_ids,
            labels,
            rationale_mask,
            tokenizer=tokenizer,
            error_token_ratio=1.0,
        )

        self.assertGreaterEqual(count, 2)
        self.assertEqual(int(corrupted[0, 2]), 6)
        self.assertEqual(int(corrupted[0, 5]), 7)
        self.assertEqual(int(corrupted[0, 1]), 0)
        self.assertEqual(int(corrupted[0, 3]), 1)
        self.assertEqual(int(corrupted[0, 4]), 2)
        self.assertEqual(int(corrupted[0, 6]), 3)
        self.assertTrue(torch.equal(recovery_labels[0, :3], torch.full((3,), -100)))
        self.assertEqual(int(recovery_labels[0, 3]), 1)


class SelectiveVocabularyTrainingTests(unittest.TestCase):
    def test_lora_only_trains_selected_input_and_output_token_rows(self) -> None:
        causal_lm = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                tie_word_embeddings=False,
            )
        )
        model = RationaleDualHeadLLM(causal_lm, hidden_size=16, pooler_num_heads=2)
        sft.apply_lora_to_backbone(model, special_token_ids=[60, 61, 62, 63])

        trainable = [(name, parameter) for name, parameter in model.causal_lm.named_parameters() if parameter.requires_grad]
        token_deltas = [parameter for name, parameter in trainable if "trainable_tokens_delta" in name]
        self.assertEqual(len(token_deltas), 2)
        self.assertTrue(all(tuple(parameter.shape) == (4, 16) for parameter in token_deltas))
        self.assertFalse(
            any(
                parameter.requires_grad
                for name, parameter in model.causal_lm.named_parameters()
                if "lm_head" in name and name.endswith("base_layer.weight")
            )
        )
        input_ids = torch.tensor([[1, 60, 2]])
        outputs = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            rationale_mask=torch.tensor([[False, True, False]]),
        )
        self.assertEqual(tuple(outputs.logits.shape), (1, 3, 64))
        outputs.logits[0, -1, 60].backward()
        self.assertTrue(any(parameter.grad is not None for parameter in token_deltas))

        policy_only = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            rationale_mask=torch.tensor([[False, True, False]]),
            compute_lm_logits=False,
        )
        self.assertIsNone(policy_only.logits)
        self.assertEqual(tuple(policy_only.policy_logits.shape), (1, 31))


class _GenerateCausalLM:
    def __init__(self, completion: list[int]) -> None:
        self.completion = completion

    def generate(self, *, input_ids: torch.Tensor, **_: object) -> torch.Tensor:
        suffix = torch.tensor(
            [self.completion] * input_ids.size(0),
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        return torch.cat((input_ids, suffix), dim=1)


class _GenerateModel:
    def __init__(self, completion: list[int]) -> None:
        self.causal_lm = _GenerateCausalLM(completion)

    def eval(self) -> None:
        return None


class GenerationValidityTests(unittest.TestCase):
    def test_unforced_canonical_generation_is_measured(self) -> None:
        tokenizer = _ActionTokenizer()
        action_token = tokenizer.action_to_id[format_action([["学生", "Pk"]])]
        completion = [0, 5, 1, 2, action_token, 3]
        batch = {
            "input_ids": torch.tensor([[99, *completion, 4]]),
            "attention_mask": torch.ones((1, len(completion) + 2), dtype=torch.long),
            "labels": torch.tensor([[-100, *completion, 4]]),
            "rationale_mask": torch.zeros((1, len(completion) + 2), dtype=torch.bool),
            "target": torch.tensor([1]),
        }
        metrics = sft.evaluate_generation_validity(
            _GenerateModel(completion),
            tokenizer,
            [batch],
            torch.device("cpu"),
            sample_limit=1,
            max_new_tokens=16,
        )

        self.assertEqual(metrics.total, 1)
        self.assertEqual(metrics.valid, 1)
        self.assertEqual(metrics.valid_rate, 1.0)
        self.assertEqual(metrics.hit_length_limit, 0)

    def test_repetitive_but_structured_generation_fails_health_gate(self) -> None:
        tokenizer = _ActionTokenizer()
        action_token = tokenizer.action_to_id[format_action([["学生", "Pk"]])]
        completion = [0, *([5, 6] * 4), 1, 2, action_token, 3]
        batch = {
            "input_ids": torch.tensor([[99, 0, 5, 1, 2, action_token, 3, 4]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.long),
            "labels": torch.tensor([[-100, 0, 5, 1, 2, action_token, 3, 4]]),
            "rationale_mask": torch.zeros((1, 8), dtype=torch.bool),
            "target": torch.tensor([1]),
        }
        metrics = sft.evaluate_generation_validity(
            _GenerateModel(completion),
            tokenizer,
            [batch],
            torch.device("cpu"),
            sample_limit=1,
            max_new_tokens=32,
        )

        self.assertEqual(metrics.structure_valid, 1)
        self.assertEqual(metrics.degenerate, 1)
        self.assertEqual(metrics.valid, 0)


class _CheckpointTokenizer:
    def save_pretrained(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "tokenizer.json").write_text("{}", encoding="utf-8")


class _CheckpointModel:
    def __init__(self) -> None:
        self.causal_lm = torch.nn.Linear(2, 2)
        self.rationale_pooler = torch.nn.Linear(2, 2)
        self.policy_head = torch.nn.Linear(2, 31)


class EpochCheckpointTests(unittest.TestCase):
    def test_epoch_checkpoint_contains_model_heads_tokenizer_and_metadata(self) -> None:
        model = _CheckpointModel()
        original_weight = model.causal_lm.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = sft.save_epoch_checkpoint(
                model,
                _CheckpointTokenizer(),
                Path(tmp),
                epoch=2,
                config=sft.get_stage_config(1),
            )

            self.assertEqual(checkpoint.name, "epoch_002")
            self.assertTrue((checkpoint / "causal_lm" / "state_dict.pt").is_file())
            self.assertTrue((checkpoint / "dual_head.pt").is_file())
            self.assertTrue((checkpoint / "tokenizer" / "tokenizer.json").is_file())
            metadata = json.loads((checkpoint / "epoch_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["epoch"], 2)
            self.assertEqual(metadata["format"], "causal_lm_state_dict")

        # 保存 epoch 快照不能 merge/unload 或修改仍在训练的模型。
        self.assertTrue(torch.equal(model.causal_lm.weight, original_weight))


if __name__ == "__main__":
    unittest.main()
