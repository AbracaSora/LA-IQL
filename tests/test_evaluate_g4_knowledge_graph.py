from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.evaluation import evaluate_g4_knowledge_graph as kg


def document(utterances: tuple[str, ...] = ("老师：平移不改变图形的形状。",)) -> kg.LessonDocument:
    return kg.LessonDocument(
        source="system_a@42",
        system="system_a",
        seed=42,
        lesson_id="1001",
        source_path="1001.json",
        metadata={"name": "平移", "subject": "数学", "stage": "小学", "grade": "五年级", "topic": ""},
        utterances=utterances,
        document_hash=kg.stable_hash(list(utterances), 64),
    )


def valid_graph(quote: str = "平移不改变图形的形状") -> dict:
    evidence = [{"utterance_id": "U0001", "quote": quote}]
    return {
        "lesson_summary": "学习平移性质",
        "nodes": [
            {"id": "N001", "name": "平移", "type": "concept", "scope": "curriculum", "discipline": "数学", "evidence": evidence},
            {"id": "N002", "name": "图形形状", "type": "concept", "scope": "curriculum", "discipline": "数学", "evidence": evidence},
        ],
        "edges": [
            {"source": "N001", "target": "N002", "relation": "has_property", "evidence": evidence}
        ],
    }


class _FakeCompletions:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            id=f"fake-{self.calls}",
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.payload, ensure_ascii=False)))],
        )


class _FakeClient:
    def __init__(self, payload: dict) -> None:
        self.completions = _FakeCompletions(payload)
        self.chat = SimpleNamespace(completions=self.completions)


class ValidationTests(unittest.TestCase):
    def test_prompt_schema_uses_scalar_enum_values(self) -> None:
        prompt = kg.document_prompt(document())
        schema_text = prompt.split("OUTPUT_SCHEMA_EXAMPLE=", 1)[1].split("\n", 1)[0]
        schema = json.loads(schema_text)
        self.assertIsInstance(schema["nodes"][0]["type"], str)
        self.assertIsInstance(schema["nodes"][0]["scope"], str)
        self.assertIsInstance(schema["edges"][0]["relation"], str)

    def test_validates_verbatim_evidence(self) -> None:
        result = kg.validate_graph(valid_graph(), document())
        self.assertEqual(len(result["nodes"]), 2)
        broken = valid_graph("文本里没有这句话")
        with self.assertRaisesRegex(ValueError, "verbatim substring"):
            kg.validate_graph(broken, document())

    def test_rejects_duplicate_canonical_names(self) -> None:
        graph = valid_graph()
        graph["nodes"][1]["name"] = " 平 移 "
        with self.assertRaisesRegex(ValueError, "duplicate canonical name"):
            kg.validate_graph(graph, document())


class MetricTests(unittest.TestCase):
    def test_path_graph_metrics_are_deterministic(self) -> None:
        evidence = [{"utterance_id": "U0001", "quote": "x"}]
        graph = {
            "nodes": [
                {"id": "N001", "name": "a", "scope": "curriculum", "discipline": "数学", "evidence": evidence},
                {"id": "N002", "name": "b", "scope": "curriculum", "discipline": "物理", "evidence": evidence},
                {"id": "N003", "name": "c", "scope": "extension", "discipline": "物理", "evidence": evidence},
            ],
            "edges": [
                {"source": "N001", "target": "N002", "relation": "related_to", "evidence": evidence},
                {"source": "N002", "target": "N003", "relation": "related_to", "evidence": evidence},
            ],
        }
        values = kg.graph_metrics(graph, 10)
        self.assertAlmostEqual(values["entity_density"], 4 / 3)
        self.assertAlmostEqual(values["relation_type_density"], 1.0)
        self.assertAlmostEqual(values["mean_shortest_path_length"], 4 / 3)
        self.assertAlmostEqual(values["curriculum_entity_ratio"], 2 / 3)
        self.assertAlmostEqual(values["cross_disciplinary_edge_ratio"], 0.5)
        self.assertEqual(values["largest_component_ratio"], 1.0)


class PipelineTests(unittest.TestCase):
    def _write_source(self, root: Path, system: str) -> Path:
        directory = root / system / "seed42"
        directory.mkdir(parents=True)
        payload = {
            "lesson_id": 1001,
            "system_id": system,
            "generation_seed": 42,
            "meta": {"name": "平移", "subject": "数学", "stage": "小学", "grade": "五年级"},
            "text": ["老师：平移不改变图形的形状。"],
        }
        (directory / "1001.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return directory

    def test_extract_resume_and_summarize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self._write_source(root, "system_a")
            b = self._write_source(root, "system_b")
            output = root / "out"
            args = argparse.Namespace(
                source=[f"system_a@42={a}", f"system_b@42={b}"],
                output_dir=output,
                model="fake-model",
                api_key_env="IGNORED",
                base_url_env="IGNORED",
                base_url=None,
                temperature=0.0,
                max_tokens=1000,
                max_input_chars=120000,
                max_retries=0,
                timeout=10.0,
                max_calls=0,
                no_response_format=False,
                allow_errors=False,
            )
            client = _FakeClient(valid_graph())
            kg.run_extract(args, client=client)
            self.assertEqual(client.completions.calls, 2)
            kg.run_extract(args, client=client)
            self.assertEqual(client.completions.calls, 2)
            kg.summarize(
                argparse.Namespace(
                    evaluation_dir=output,
                    target_system="system_a",
                    baseline_system=["system_b"],
                    bootstrap_samples=100,
                    bootstrap_seed=7,
                    audit_items_per_system=20,
                    audit_seed=7,
                )
            )
            summary = json.loads((output / "g4_kg_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["comparisons"][0]["difference_entity_density"], 0.0)
            self.assertTrue((output / "paper_knowledge_construction_table.csv").is_file())
            audit = (output / "human_graph_audit_template.csv").read_text(encoding="utf-8-sig")
            self.assertNotIn("system_a", audit)
            self.assertNotIn("system_b", audit)


if __name__ == "__main__":
    unittest.main()
