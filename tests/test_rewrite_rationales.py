from __future__ import annotations

import unittest
import os
import tempfile
from pathlib import Path

from scripts.data.rewrite_rationales import (
    ResponseValidationError,
    build_user_prompt,
    is_rewrite_candidate,
    load_simple_dotenv,
    parse_json_object,
    validate_response,
)


class RewriteRationalePromptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = {
            "lesson_id": 1,
            "state": {
                "text": [
                    "老师：请回顾相似三角形有哪些性质？",
                    "学生：对应角相等，对应边成比例。",
                ],
                "action_history": [["老师", "Ipk"], ["学生", "Pk"]],
            },
            "action": [["老师", "Ipk"]],
            "explanation": "执行该动作是为了巩固知识。",
        }

    def test_prompt_does_not_copy_old_rationale(self) -> None:
        prompt = build_user_prompt(self.record, "sample.json:0")
        self.assertNotIn(self.record["explanation"], prompt)
        self.assertIn("相似三角形", prompt)
        self.assertIn("提问：目标角色提出问题", prompt)
        self.assertIn("回忆、辨认或确认客观基础内容", prompt)

    def test_parser_accepts_fenced_json(self) -> None:
        value = parse_json_object('```json\n{"evidence_quote":"对应角相等","rationale":"文本"}\n```')
        self.assertEqual(value["evidence_quote"], "对应角相等")

    def test_valid_response_uses_only_length_contract(self) -> None:
        payload = {
            "evidence_quote": "无需程序核验的证据",
            "rationale": (
                "学生已经说出“对应角相等，对应边成比例”，说明性质回顾已经完成。"
                "当前更需要沿着已有事实检查判定方法是否同样清楚，使复习从性质自然推进到相邻知识点。"
            ),
        }
        rationale, evidence = validate_response(payload)
        self.assertTrue(rationale)
        self.assertEqual(evidence, "无需程序核验的证据")

    def test_semantic_issues_do_not_trigger_programmatic_rejection(self) -> None:
        payload = {
            "evidence_quote": "不匹配当前 state 也不阻断生成",
            "rationale": "学生说出对应角相等，执行该动作是为了继续采用基础知识类提问并选择老师:Ipk，同时推进课堂讨论。",
        }
        rationale, _ = validate_response(payload)
        self.assertIn("老师:Ipk", rationale)

    def test_rejects_too_short_rationale(self) -> None:
        with self.assertRaises(ResponseValidationError) as caught:
            validate_response({"rationale": "太短。"})
        self.assertIn("少于 35", str(caught.exception))

    def test_rejects_too_long_rationale(self) -> None:
        with self.assertRaises(ResponseValidationError) as caught:
            validate_response({"rationale": "长" * 141})
        self.assertIn("超过 140", str(caught.exception))

    def test_empty_unlabeled_transition_is_not_rewritten(self) -> None:
        record = {"state": self.record["state"], "action": [], "explanation": ""}
        self.assertFalse(is_rewrite_candidate(record))

    def test_builtin_dotenv_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                "# comment\nTEST_RATIONALE_ENV='https://api.example/v1'\n",
                encoding="utf-8",
            )
            os.environ.pop("TEST_RATIONALE_ENV", None)
            try:
                load_simple_dotenv(path)
                self.assertEqual(os.environ["TEST_RATIONALE_ENV"], "https://api.example/v1")
            finally:
                os.environ.pop("TEST_RATIONALE_ENV", None)

if __name__ == "__main__":
    unittest.main()
