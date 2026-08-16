"""G4-KG: evidence-grounded classroom knowledge-graph evaluation.

The evaluator follows the knowledge-construction section of Song et al.
(2026): an LLM extracts curriculum and extension knowledge points and their
relations from each complete lesson trajectory; deterministic code then
computes graph metrics.  Graph extraction and metric computation are kept
separate so the numerical results never depend on an LLM's arithmetic.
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
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Protocol


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "baselines/contracts/g4_knowledge_graph_v1.json"
METRIC_VERSION = "g4-kg-v1"
PROMPT_VERSION = "g4-kg-extractor-v2"


def load_contract() -> dict[str, Any]:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


CONTRACT = load_contract()
NODE_TYPES = frozenset(CONTRACT["node_types"])
DISCIPLINES = frozenset(CONTRACT["disciplines"])
RELATION_TYPES = frozenset(CONTRACT["relation_types"])
SCOPES = frozenset(CONTRACT["knowledge_scopes"])
SUBSTANTIVE_METRICS = (
    "entity_density",
    "relation_type_density",
    "mean_shortest_path_length",
    "curriculum_entity_ratio",
    "extension_entity_ratio",
    "cross_disciplinary_edge_ratio",
    "largest_component_ratio",
)
ALL_METRICS = (
    "node_count",
    "edge_count",
    "relation_type_count",
    "discipline_count",
    *SUBSTANTIVE_METRICS,
    "reachable_pair_ratio",
    "reachable_pair_mean_shortest_path",
    "entities_per_100_utterances",
)


EXTRACTOR_SYSTEM_PROMPT = """你是课堂知识图谱标注员。任务是从给定的完整课堂文本中抽取文本明确出现的教学知识，而不是评价教师，也不能补充常识。

严格规则：
1. 只抽取对本课知识学习有意义的概念、事实、方法、例子、文本要素、人物、地点或事件；不抽取寒暄、课堂管理、泛化教学动作。
2. 合并同义表述，每个知识实体只保留一个规范名称。
3. scope=curriculum 表示直接服务于给定课题及该学段课程内容；scope=extension 表示课堂中明确出现、相关但超出本课核心内容的拓展知识。
4. discipline 必须从给定枚举选择。跨学科实体按它实际所属学科标注，不要全部复制元数据中的主学科。
5. relation 必须从给定枚举选择。related_to 仅在其他关系均不适用时使用。
6. 每个实体和每条关系必须提供至少一条证据。quote 必须逐字复制对应 utterance_id 中的一段非空文本，禁止改写。
7. 不要创建孤立的虚构知识，不要根据模型自身知识推断文本未说出的关系。
8. 只返回一个 JSON 对象，不要 Markdown，不要解释。"""


@dataclass(frozen=True)
class LessonDocument:
    source: str
    system: str
    seed: int
    lesson_id: str
    source_path: str
    metadata: dict[str, str]
    utterances: tuple[str, ...]
    document_hash: str


class ChatCompletionsClient(Protocol):
    class _Chat(Protocol):
        class _Completions(Protocol):
            def create(self, **kwargs: Any) -> Any: ...

        completions: _Completions

    chat: _Chat


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(value: Any, length: int = 32) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:length]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    fieldnames = fieldnames or (list(rows[0]) if rows else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        if fieldnames:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "not-a-git-repository"


def parse_source(value: str) -> tuple[str, int, Path]:
    if "=" not in value or "@" not in value.split("=", 1)[0]:
        raise ValueError(f"--source must be SYSTEM@SEED=PATH, got {value!r}")
    label, raw_path = value.split("=", 1)
    system, raw_seed = label.rsplit("@", 1)
    if not system:
        raise ValueError(f"empty system in source {value!r}")
    return system, int(raw_seed), Path(raw_path)


def _metadata(payload: dict[str, Any]) -> dict[str, str]:
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else payload
    return {
        key: str(meta.get(key, payload.get(key, "")) or "").strip()
        for key in ("name", "subject", "stage", "grade", "topic")
    }


def _utterances(payload: dict[str, Any]) -> list[str]:
    if isinstance(payload.get("transcript"), list):
        values = []
        for row in payload["transcript"]:
            if not isinstance(row, dict):
                continue
            role = str(row.get("role", "")).strip()
            content = str(row.get("content", "")).strip()
            if content:
                values.append(f"{role}：{content}" if role else content)
        return values
    if isinstance(payload.get("text"), list):
        return [str(value).strip() for value in payload["text"] if str(value).strip()]
    if isinstance(payload.get("turn_records"), list):
        values = []
        for row in payload["turn_records"]:
            if not isinstance(row, dict):
                continue
            utterance = str(row.get("selected_utterance", "")).strip()
            action = row.get("selected_action")
            role = str(action[0]).strip() if isinstance(action, list) and action else ""
            if utterance:
                values.append(f"{role}：{utterance}" if role else utterance)
        return values
    return []


def load_documents(source_specs: Iterable[str]) -> tuple[list[LessonDocument], list[dict[str, Any]]]:
    documents: list[LessonDocument] = []
    audits: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    for spec in source_specs:
        system, seed, directory = parse_source(spec)
        files = sorted(directory.glob("*.json")) if directory.is_dir() else []
        errors: list[str] = []
        source_docs: list[LessonDocument] = []
        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                lesson_id = str(payload.get("lesson_id", payload.get("id", path.stem))).split("_")[0]
                utterances = _utterances(payload)
                if not utterances:
                    raise ValueError("no classroom utterances")
                actual_system = payload.get("system_id")
                if system != "expert" and actual_system is not None and str(actual_system) != system:
                    raise ValueError(f"system_id={actual_system!r}, expected {system!r}")
                actual_seed = payload.get("generation_seed", payload.get("model_seed"))
                if system != "expert" and actual_seed is not None and int(actual_seed) != seed:
                    raise ValueError(f"seed={actual_seed!r}, expected {seed}")
                key = (system, seed, lesson_id)
                if key in seen:
                    raise ValueError(f"duplicate document key {key}")
                seen.add(key)
                metadata = _metadata(payload)
                document_hash = stable_hash(
                    {"metadata": metadata, "utterances": utterances}, 64
                )
                source_docs.append(
                    LessonDocument(
                        source=f"{system}@{seed}",
                        system=system,
                        seed=seed,
                        lesson_id=lesson_id,
                        source_path=str(path),
                        metadata=metadata,
                        utterances=tuple(utterances),
                        document_hash=document_hash,
                    )
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
        audits.append(
            {
                "source": f"{system}@{seed}",
                "path": str(directory),
                "file_count": len(files),
                "usable_documents": len(source_docs),
                "eligible": bool(source_docs) and not errors,
                "errors": " | ".join(errors),
            }
        )
        documents.extend(source_docs)
    if not documents:
        raise ValueError("no usable lesson documents")
    bad = [row for row in audits if not row["eligible"]]
    if bad:
        raise ValueError("ineligible sources: " + "; ".join(row["source"] for row in bad))
    return documents, audits


def document_prompt(document: LessonDocument) -> str:
    utterances = "\n".join(
        f"[U{index:04d}] {text}" for index, text in enumerate(document.utterances, 1)
    )
    schema = {
        "lesson_summary": "不超过100字",
        "nodes": [
            {
                "id": "N001",
                "name": "规范化知识实体名称",
                "type": "concept",
                "scope": "curriculum",
                "discipline": "数学",
                "evidence": [{"utterance_id": "U0001", "quote": "逐字证据"}],
            }
        ],
        "edges": [
            {
                "source": "N001",
                "target": "N002",
                "relation": "has_property",
                "evidence": [{"utterance_id": "U0001", "quote": "逐字证据"}],
            }
        ],
    }
    return (
        f"METRIC_VERSION={METRIC_VERSION}\n"
        f"PROMPT_VERSION={PROMPT_VERSION}\n"
        f"LESSON_METADATA={canonical_json(document.metadata)}\n"
        f"ALLOWED_NODE_TYPES={canonical_json(sorted(NODE_TYPES))}\n"
        f"ALLOWED_SCOPES={canonical_json(sorted(SCOPES))}\n"
        f"ALLOWED_DISCIPLINES={canonical_json(sorted(DISCIPLINES))}\n"
        f"ALLOWED_RELATIONS={canonical_json(sorted(RELATION_TYPES))}\n"
        f"OUTPUT_SCHEMA_EXAMPLE={canonical_json(schema)}\n"
        "CLASSROOM_TRANSCRIPT:\n"
        f"{utterances}"
    )


def _normalized_text(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).casefold()


def _validate_evidence(value: Any, utterance_map: dict[str, str], location: str) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{location}.evidence must be a non-empty list")
    output: list[dict[str, str]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"{location}.evidence[{index}] must be an object")
        utterance_id = str(item.get("utterance_id", ""))
        quote = str(item.get("quote", "")).strip()
        if utterance_id not in utterance_map:
            raise ValueError(f"{location}: unknown evidence utterance {utterance_id!r}")
        if not quote or _normalized_text(quote) not in _normalized_text(utterance_map[utterance_id]):
            raise ValueError(f"{location}: quote is not a verbatim substring of {utterance_id}")
        output.append({"utterance_id": utterance_id, "quote": quote})
    return output


def validate_graph(value: dict[str, Any], document: LessonDocument) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("extractor response must be a JSON object")
    raw_nodes, raw_edges = value.get("nodes"), value.get("edges")
    if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
        raise ValueError("nodes and edges must be lists")
    if len(raw_nodes) > 250 or len(raw_edges) > 800:
        raise ValueError("graph exceeds safety bounds (250 nodes, 800 edges)")
    utterance_map = {
        f"U{index:04d}": text for index, text in enumerate(document.utterances, 1)
    }
    nodes: list[dict[str, Any]] = []
    node_ids: set[str] = set()
    node_names: set[str] = set()
    for index, item in enumerate(raw_nodes):
        location = f"nodes[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{location} must be an object")
        node_id = str(item.get("id", ""))
        name = str(item.get("name", "")).strip()
        node_type = str(item.get("type", ""))
        scope = str(item.get("scope", ""))
        discipline = str(item.get("discipline", ""))
        if not re.fullmatch(r"N\d{3,4}", node_id) or node_id in node_ids:
            raise ValueError(f"{location}: invalid or duplicate id {node_id!r}")
        normalized_name = _normalized_text(name)
        if not normalized_name or normalized_name in node_names:
            raise ValueError(f"{location}: empty or duplicate canonical name {name!r}")
        if node_type not in NODE_TYPES:
            raise ValueError(f"{location}.type={node_type!r} outside frozen enum")
        if scope not in SCOPES:
            raise ValueError(f"{location}.scope={scope!r} outside frozen enum")
        if discipline not in DISCIPLINES:
            raise ValueError(f"{location}.discipline={discipline!r} outside frozen enum")
        node_ids.add(node_id)
        node_names.add(normalized_name)
        nodes.append(
            {
                "id": node_id,
                "name": name,
                "type": node_type,
                "scope": scope,
                "discipline": discipline,
                "evidence": _validate_evidence(item.get("evidence"), utterance_map, location),
            }
        )
    edges: list[dict[str, Any]] = []
    edge_keys: set[tuple[str, str, str]] = set()
    for index, item in enumerate(raw_edges):
        location = f"edges[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{location} must be an object")
        source, target = str(item.get("source", "")), str(item.get("target", ""))
        relation = str(item.get("relation", ""))
        key = (source, target, relation)
        if source not in node_ids or target not in node_ids or source == target:
            raise ValueError(f"{location}: invalid endpoints")
        if relation not in RELATION_TYPES:
            raise ValueError(f"{location}: relation outside frozen enum")
        if key in edge_keys:
            raise ValueError(f"{location}: duplicate directed typed edge")
        edge_keys.add(key)
        edges.append(
            {
                "source": source,
                "target": target,
                "relation": relation,
                "evidence": _validate_evidence(item.get("evidence"), utterance_map, location),
            }
        )
    return {
        "lesson_summary": str(value.get("lesson_summary", "")).strip()[:200],
        "nodes": nodes,
        "edges": edges,
    }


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
            raise ValueError("extractor response contains no JSON object")
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("extractor response must be an object")
    return parsed


def completion_text(response: Any) -> str:
    content = response.choices[0].message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def create_openai_client(api_key: str, base_url: str | None, timeout: float) -> Any:
    from openai import OpenAI

    kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def extractor_fingerprint(args: argparse.Namespace) -> str:
    return stable_hash(
        {
            "metric_version": METRIC_VERSION,
            "prompt_version": PROMPT_VERSION,
            "contract": CONTRACT,
            "model": args.model,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "response_format": not args.no_response_format,
        },
        32,
    )


def graph_path(output_dir: Path, fingerprint: str, document: LessonDocument) -> Path:
    return output_dir / "graphs" / fingerprint / document.system / f"seed{document.seed}" / f"{document.lesson_id}.json"


def run_extract(args: argparse.Namespace, client: ChatCompletionsClient | None = None) -> None:
    documents, audits = load_documents(args.source)
    write_csv(args.output_dir / "source_audit.csv", audits)
    fingerprint = extractor_fingerprint(args)
    source_manifest = [
        {
            "source": document.source,
            "lesson_id": document.lesson_id,
            "source_path": document.source_path,
            "document_hash": document.document_hash,
            "utterance_count": len(document.utterances),
        }
        for document in documents
    ]
    config = {
        "metric_version": METRIC_VERSION,
        "prompt_version": PROMPT_VERSION,
        "extractor_fingerprint": fingerprint,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "response_format": not args.no_response_format,
        "contract_path": str(CONTRACT_PATH),
        "contract_sha256": stable_hash(CONTRACT, 64),
        "git_commit": git_commit(),
        "sources": list(args.source),
        "documents": source_manifest,
    }
    write_json(args.output_dir / "extraction_config.json", config)
    pending: list[LessonDocument] = []
    for document in documents:
        path = graph_path(args.output_dir, fingerprint, document)
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if (
                cached.get("document_hash") == document.document_hash
                and cached.get("extractor_fingerprint") == fingerprint
            ):
                continue
            raise ValueError(f"incompatible cached graph: {path}")
        pending.append(document)
    if args.max_calls > 0:
        pending = pending[: args.max_calls]
    if pending and client is None:
        try:
            from dotenv import load_dotenv

            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise RuntimeError(f"missing API key environment variable {args.api_key_env}")
        base_url = args.base_url or os.environ.get(args.base_url_env)
        client = create_openai_client(api_key, base_url, args.timeout)
    failures: list[str] = []
    for call_index, document in enumerate(pending, 1):
        prompt = document_prompt(document)
        if len(prompt) > args.max_input_chars:
            failures.append(f"{document.source}/{document.lesson_id}: input has {len(prompt)} chars")
            continue
        last_error: Exception | None = None
        last_raw = ""
        for attempt in range(args.max_retries + 1):
            try:
                assert client is not None
                retry_note = ""
                if attempt:
                    retry_note = (
                        f"\nRETRY_NONCE={attempt}. 上一输出未通过严格 JSON/证据校验；"
                        "请从原文重新抽取，尤其确保 quote 是对应发言的逐字子串。"
                        f"上一错误={type(last_error).__name__}: {last_error}"
                    )
                kwargs: dict[str, Any] = {
                    "model": args.model,
                    "messages": [
                        {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt + retry_note},
                    ],
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                }
                if not args.no_response_format:
                    kwargs["response_format"] = {"type": "json_object"}
                response = client.chat.completions.create(**kwargs)
                raw = completion_text(response)
                last_raw = raw
                graph = validate_graph(extract_json_object(raw), document)
                artifact = {
                    "metric_version": METRIC_VERSION,
                    "prompt_version": PROMPT_VERSION,
                    "extractor_fingerprint": fingerprint,
                    "document_hash": document.document_hash,
                    "source": document.source,
                    "system": document.system,
                    "seed": document.seed,
                    "lesson_id": document.lesson_id,
                    "source_path": document.source_path,
                    "metadata": document.metadata,
                    "utterance_count": len(document.utterances),
                    "request_id": str(getattr(response, "id", "") or "") or None,
                    "graph": graph,
                    "raw_response": raw,
                }
                path = graph_path(args.output_dir, fingerprint, document)
                write_json(path, artifact)
                append_jsonl(
                    args.output_dir / "extraction_events.jsonl",
                    {"status": "ok", "source": document.source, "lesson_id": document.lesson_id, "path": str(path)},
                )
                print(f"extract {call_index}/{len(pending)} {document.source}/{document.lesson_id} ok", flush=True)
                last_error = None
                break
            except Exception as exc:  # Provider exception types vary.
                last_error = exc
                if attempt < args.max_retries:
                    time.sleep(min(8.0, 2.0**attempt))
        if last_error is not None:
            message = f"{document.source}/{document.lesson_id}: {type(last_error).__name__}: {last_error}"
            failures.append(message)
            append_jsonl(
                args.output_dir / "extraction_events.jsonl",
                {"status": "error", "source": document.source, "lesson_id": document.lesson_id, "error": message},
            )
            if last_raw:
                append_jsonl(
                    args.output_dir / "failed_responses.jsonl",
                    {
                        "extractor_fingerprint": fingerprint,
                        "source": document.source,
                        "lesson_id": document.lesson_id,
                        "error": message,
                        "raw_response": last_raw,
                    },
                )
            print(f"extract {call_index}/{len(pending)} {message}", flush=True)
    if failures and not args.allow_errors:
        raise RuntimeError("knowledge-graph extraction incomplete:\n" + "\n".join(failures))


def connected_components(adjacency: dict[str, set[str]]) -> list[set[str]]:
    remaining = set(adjacency)
    components: list[set[str]] = []
    while remaining:
        start = min(remaining)
        component = {start}
        queue = deque([start])
        remaining.remove(start)
        while queue:
            current = queue.popleft()
            for neighbour in sorted(adjacency[current]):
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    component.add(neighbour)
                    queue.append(neighbour)
        components.append(component)
    return sorted(components, key=lambda value: (-len(value), sorted(value)))


def pair_distances(adjacency: dict[str, set[str]], nodes: set[str]) -> list[int]:
    distances: list[int] = []
    ordered = sorted(nodes)
    for source_index, source in enumerate(ordered):
        found = {source: 0}
        queue = deque([source])
        while queue:
            current = queue.popleft()
            for neighbour in adjacency[current]:
                if neighbour not in found:
                    found[neighbour] = found[current] + 1
                    queue.append(neighbour)
        for target in ordered[source_index + 1 :]:
            if target in found:
                distances.append(found[target])
    return distances


def graph_metrics(graph: dict[str, Any], utterance_count: int) -> dict[str, float | int | None]:
    nodes, edges = graph["nodes"], graph["edges"]
    node_ids = [str(node["id"]) for node in nodes]
    adjacency = {node_id: set() for node_id in node_ids}
    incident_types = {node_id: set() for node_id in node_ids}
    unique_pairs: set[tuple[str, str]] = set()
    for edge in edges:
        source, target = str(edge["source"]), str(edge["target"])
        pair = tuple(sorted((source, target)))
        unique_pairs.add(pair)
        adjacency[source].add(target)
        adjacency[target].add(source)
        incident_types[source].add(str(edge["relation"]))
        incident_types[target].add(str(edge["relation"]))
    n = len(nodes)
    components = connected_components(adjacency) if n else []
    largest = components[0] if components else set()
    lcc_distances = pair_distances(adjacency, largest) if len(largest) > 1 else []
    reachable_distances = pair_distances(adjacency, set(node_ids)) if n > 1 else []
    possible_pairs = n * (n - 1) // 2
    node_by_id = {str(node["id"]): node for node in nodes}
    eligible_cross = 0
    cross = 0
    generic = "通用/其他"
    for source, target in unique_pairs:
        left = str(node_by_id[source]["discipline"])
        right = str(node_by_id[target]["discipline"])
        if left != generic and right != generic:
            eligible_cross += 1
            cross += int(left != right)
    return {
        "node_count": n,
        "edge_count": len(edges),
        "relation_type_count": len({str(edge["relation"]) for edge in edges}),
        "discipline_count": len({str(node["discipline"]) for node in nodes if str(node["discipline"]) != generic}),
        "entity_density": (2 * len(unique_pairs) / n) if n else None,
        "relation_type_density": (mean(len(incident_types[node_id]) for node_id in node_ids) if n else None),
        "mean_shortest_path_length": (mean(lcc_distances) if lcc_distances else (0.0 if n == 1 else None)),
        "curriculum_entity_ratio": (sum(node["scope"] == "curriculum" for node in nodes) / n if n else None),
        "extension_entity_ratio": (sum(node["scope"] == "extension" for node in nodes) / n if n else None),
        "cross_disciplinary_edge_ratio": (cross / eligible_cross if eligible_cross else None),
        "largest_component_ratio": (len(largest) / n if n else None),
        "reachable_pair_ratio": (len(reachable_distances) / possible_pairs if possible_pairs else (1.0 if n == 1 else None)),
        "reachable_pair_mean_shortest_path": (mean(reachable_distances) if reachable_distances else (0.0 if n == 1 else None)),
        "entities_per_100_utterances": (100 * n / utterance_count if utterance_count else None),
    }


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def bootstrap_ci(values: list[float], samples: int, seed: int) -> tuple[float, float | None, float | None]:
    if not values:
        raise ValueError("bootstrap_ci requires at least one value")
    observed = mean(values)
    if samples <= 0:
        return observed, None, None
    rng = random.Random(seed)
    draws = [mean(values[rng.randrange(len(values))] for _ in values) for _ in range(samples)]
    return observed, percentile(draws, 0.025), percentile(draws, 0.975)


def sign_flip_pvalue(values: list[float], samples: int, seed: int) -> float | None:
    if not values:
        return None
    observed = abs(mean(values))
    if len(values) <= 16:
        total = 1 << len(values)
        extreme = 0
        for mask in range(total):
            draw = mean(value if mask & (1 << index) else -value for index, value in enumerate(values))
            extreme += abs(draw) >= observed - 1e-12
        return extreme / total
    rng = random.Random(seed)
    extreme = 0
    for _ in range(samples):
        draw = mean(value if rng.randrange(2) else -value for value in values)
        extreme += abs(draw) >= observed - 1e-12
    return (extreme + 1) / (samples + 1)


def holm_adjust(pvalues: dict[str, float | None]) -> dict[str, float | None]:
    available = sorted(((key, value) for key, value in pvalues.items() if value is not None), key=lambda item: item[1])
    adjusted: dict[str, float | None] = {key: None for key in pvalues}
    running = 0.0
    count = len(available)
    for rank, (key, value) in enumerate(available):
        running = max(running, min(1.0, (count - rank) * float(value)))
        adjusted[key] = running
    return adjusted


def _graph_artifacts(evaluation_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config_path = evaluation_dir / "extraction_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"missing extraction config: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    fingerprint = config["extractor_fingerprint"]
    expected = {
        (row["source"], str(row["lesson_id"]), row["document_hash"])
        for row in config["documents"]
    }
    artifacts: list[dict[str, Any]] = []
    for path in sorted((evaluation_dir / "graphs" / fingerprint).glob("**/*.json")):
        artifact = json.loads(path.read_text(encoding="utf-8"))
        key = (artifact["source"], str(artifact["lesson_id"]), artifact["document_hash"])
        if key in expected:
            artifacts.append(artifact)
    found = {(row["source"], str(row["lesson_id"]), row["document_hash"]) for row in artifacts}
    missing = expected - found
    if missing:
        raise RuntimeError(f"missing {len(missing)} graph artifacts; extraction is incomplete")
    return config, artifacts


def write_human_audit_materials(
    evaluation_dir: Path,
    artifacts: list[dict[str, Any]],
    items_per_system: int,
    audit_seed: int,
) -> None:
    candidates_by_system: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for artifact in artifacts:
        graph = artifact["graph"]
        node_by_id = {str(node["id"]): node for node in graph["nodes"]}
        for index, node in enumerate(graph["nodes"]):
            evidence = " | ".join(
                f"{item['utterance_id']}: {item['quote']}" for item in node["evidence"]
            )
            candidates_by_system[artifact["system"]].append(
                {
                    "system": artifact["system"],
                    "seed": artifact["seed"],
                    "lesson_id": artifact["lesson_id"],
                    "lesson_name": artifact["metadata"].get("name", ""),
                    "subject": artifact["metadata"].get("subject", ""),
                    "item_type": "node",
                    "item_text": f"{node['name']} | type={node['type']} | scope={node['scope']} | discipline={node['discipline']}",
                    "evidence": evidence,
                    "item_index": index,
                }
            )
        for index, edge in enumerate(graph["edges"]):
            source = node_by_id[str(edge["source"])]["name"]
            target = node_by_id[str(edge["target"])]["name"]
            evidence = " | ".join(
                f"{item['utterance_id']}: {item['quote']}" for item in edge["evidence"]
            )
            candidates_by_system[artifact["system"]].append(
                {
                    "system": artifact["system"],
                    "seed": artifact["seed"],
                    "lesson_id": artifact["lesson_id"],
                    "lesson_name": artifact["metadata"].get("name", ""),
                    "subject": artifact["metadata"].get("subject", ""),
                    "item_type": "edge",
                    "item_text": f"{source} --{edge['relation']}--> {target}",
                    "evidence": evidence,
                    "item_index": index,
                }
            )
    selected: list[dict[str, Any]] = []
    for system, candidates in sorted(candidates_by_system.items()):
        ordered = sorted(
            candidates,
            key=lambda row: stable_hash(
                [audit_seed, system, row["seed"], row["lesson_id"], row["item_type"], row["item_index"]],
                32,
            ),
        )
        selected.extend(ordered[:items_per_system] if items_per_system > 0 else ordered)
    template_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    for row in selected:
        audit_item_id = "KGA-" + stable_hash(
            [audit_seed, row["system"], row["seed"], row["lesson_id"], row["item_type"], row["item_index"]],
            20,
        )
        template_rows.append(
            {
                "audit_item_id": audit_item_id,
                "lesson_id": row["lesson_id"],
                "lesson_name": row["lesson_name"],
                "subject": row["subject"],
                "item_type": row["item_type"],
                "item_text": row["item_text"],
                "evidence": row["evidence"],
                "evaluator_id": "",
                "evidence_supports_item_0_or_1": "",
                "scope_or_relation_correct_0_or_1": "",
                "notes": "",
            }
        )
        manifest_rows.append(
            {
                "audit_item_id": audit_item_id,
                "system": row["system"],
                "seed": row["seed"],
                "lesson_id": row["lesson_id"],
                "item_type": row["item_type"],
                "item_index": row["item_index"],
            }
        )
    write_csv(evaluation_dir / "human_graph_audit_template.csv", template_rows)
    write_csv(evaluation_dir / "human_graph_audit_manifest.csv", manifest_rows)


def summarize(args: argparse.Namespace) -> None:
    config, artifacts = _graph_artifacts(args.evaluation_dir)
    metric_rows: list[dict[str, Any]] = []
    for artifact in artifacts:
        values = graph_metrics(artifact["graph"], int(artifact["utterance_count"]))
        metric_rows.append(
            {
                "system": artifact["system"],
                "seed": int(artifact["seed"]),
                "lesson_id": str(artifact["lesson_id"]),
                "document_hash": artifact["document_hash"],
                **values,
            }
        )
    metric_rows.sort(key=lambda row: (row["system"], row["seed"], row["lesson_id"]))
    write_csv(args.evaluation_dir / "graph_metrics.csv", metric_rows)

    by_system_lesson: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        by_system_lesson[(row["system"], row["lesson_id"])].append(row)
    lesson_rows: list[dict[str, Any]] = []
    for (system, lesson_id), rows in sorted(by_system_lesson.items()):
        reduced: dict[str, Any] = {"system": system, "lesson_id": lesson_id, "seed_count": len(rows)}
        for metric in ALL_METRICS:
            values = [float(row[metric]) for row in rows if row.get(metric) is not None]
            reduced[metric] = mean(values) if values else None
        lesson_rows.append(reduced)
    write_csv(args.evaluation_dir / "lesson_metrics_seed_reduced.csv", lesson_rows)

    system_rows: list[dict[str, Any]] = []
    systems = sorted({row["system"] for row in lesson_rows})
    for system in systems:
        rows = [row for row in lesson_rows if row["system"] == system]
        summary: dict[str, Any] = {"system": system, "lesson_count": len(rows)}
        for metric in ALL_METRICS:
            values = [float(row[metric]) for row in rows if row.get(metric) is not None]
            summary[f"{metric}_mean"] = mean(values) if values else None
            summary[f"{metric}_sd"] = stdev(values) if len(values) > 1 else (0.0 if values else None)
        system_rows.append(summary)
    write_csv(args.evaluation_dir / "system_summary.csv", system_rows)
    paper_rows = [
        {
            "system": row["system"],
            "lesson_count": row["lesson_count"],
            "entity_density": row["entity_density_mean"],
            "relation_type_density": row["relation_type_density_mean"],
            "mean_shortest_path_length": row["mean_shortest_path_length_mean"],
        }
        for row in system_rows
    ]
    write_csv(args.evaluation_dir / "paper_knowledge_construction_table.csv", paper_rows)

    pair_rows: list[dict[str, Any]] = []
    pair_summaries: list[dict[str, Any]] = []
    target = args.target_system
    baselines = args.baseline_system or [system for system in systems if system != target]
    index = {(row["system"], row["lesson_id"]): row for row in lesson_rows}
    for baseline in baselines:
        lessons = sorted(
            {lesson for system, lesson in index if system == target}
            & {lesson for system, lesson in index if system == baseline}
        )
        if not lessons:
            raise ValueError(f"no shared lessons for {target} vs {baseline}")
        comparison_rows: list[dict[str, Any]] = []
        for lesson_id in lessons:
            left, right = index[(target, lesson_id)], index[(baseline, lesson_id)]
            row: dict[str, Any] = {
                "comparison": f"{target}_vs_{baseline}",
                "target_system": target,
                "baseline_system": baseline,
                "lesson_id": lesson_id,
            }
            for metric in SUBSTANTIVE_METRICS:
                a, b = left.get(metric), right.get(metric)
                row[f"target_{metric}"] = a
                row[f"baseline_{metric}"] = b
                row[f"difference_{metric}"] = (float(a) - float(b)) if a is not None and b is not None else None
            pair_rows.append(row)
            comparison_rows.append(row)
        summary = {
            "comparison": f"{target}_vs_{baseline}",
            "target_system": target,
            "baseline_system": baseline,
            "lesson_count": len(lessons),
            "difference_definition": "target_minus_baseline",
        }
        pvalues: dict[str, float | None] = {}
        for metric in SUBSTANTIVE_METRICS:
            values = [
                float(row[f"difference_{metric}"])
                for row in comparison_rows
                if row.get(f"difference_{metric}") is not None
            ]
            observed, low, high = bootstrap_ci(
                values, args.bootstrap_samples, args.bootstrap_seed + int(stable_hash(metric, 8), 16)
            )
            summary[f"difference_{metric}"] = observed if values else None
            summary[f"difference_{metric}_ci_low"] = low
            summary[f"difference_{metric}_ci_high"] = high
            pvalues[metric] = sign_flip_pvalue(
                values, args.bootstrap_samples, args.bootstrap_seed + int(stable_hash([baseline, metric], 8), 16)
            )
            summary[f"difference_{metric}_p"] = pvalues[metric]
        adjusted = holm_adjust(pvalues)
        for metric in SUBSTANTIVE_METRICS:
            summary[f"difference_{metric}_holm_p"] = adjusted[metric]
        pair_summaries.append(summary)
    write_csv(args.evaluation_dir / "pairwise_lesson_differences.csv", pair_rows)
    write_csv(args.evaluation_dir / "pairwise_summary.csv", pair_summaries)
    write_human_audit_materials(
        args.evaluation_dir, artifacts, args.audit_items_per_system, args.audit_seed
    )
    write_json(
        args.evaluation_dir / "g4_kg_summary.json",
        {
            "metric_version": METRIC_VERSION,
            "extractor_fingerprint": config["extractor_fingerprint"],
            "metric_definitions": CONTRACT["metric_operationalization"],
            "interpretation": CONTRACT["interpretation"],
            "no_composite_score": True,
            "systems": system_rows,
            "comparisons": pair_summaries,
        },
    )
    print(f"summarized {len(metric_rows)} graphs across {len(systems)} systems", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract", help="extract evidence-grounded graphs with an OpenAI-compatible LLM")
    extract.add_argument("--source", action="append", required=True, help="SYSTEM@SEED=PATH")
    extract.add_argument("--output-dir", type=Path, default=Path("artifacts/g4_kg"))
    extract.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"))
    extract.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    extract.add_argument("--base-url-env", default="DEEPSEEK_BASE_URL")
    extract.add_argument("--base-url")
    extract.add_argument("--temperature", type=float, default=0.0)
    extract.add_argument("--max-tokens", type=int, default=8192)
    extract.add_argument("--max-input-chars", type=int, default=120000)
    extract.add_argument("--max-retries", type=int, default=2)
    extract.add_argument("--timeout", type=float, default=180.0)
    extract.add_argument("--max-calls", type=int, default=0)
    extract.add_argument("--no-response-format", action="store_true")
    extract.add_argument("--allow-errors", action="store_true")
    extract.set_defaults(func=run_extract)

    summary = subparsers.add_parser("summarize", help="compute graph metrics and lesson-cluster comparisons")
    summary.add_argument("--evaluation-dir", type=Path, default=Path("artifacts/g4_kg"))
    summary.add_argument("--target-system", required=True)
    summary.add_argument("--baseline-system", action="append")
    summary.add_argument("--bootstrap-samples", type=int, default=10000)
    summary.add_argument("--bootstrap-seed", type=int, default=20260810)
    summary.add_argument("--audit-items-per-system", type=int, default=20)
    summary.add_argument("--audit-seed", type=int, default=20260810)
    summary.set_defaults(func=summarize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
