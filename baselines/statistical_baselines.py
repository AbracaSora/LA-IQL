"""在正式数据划分上生成低资源、可复现的离散动作策略基线。"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from iqlearning.actions import END_INDEX, action_to_index, index_to_action

SPLIT_ROOT = REPO_ROOT / "artifacts" / "g1_formal" / "splits"
EXPERIMENT_TAG = "formal_100"
OUTPUT_ROOT = REPO_ROOT / "traj_baselines" / EXPERIMENT_TAG
MODEL_PATH = REPO_ROOT / "artifacts" / "g1_formal" / "statistical_baseline_model_100.json"
SEEDS = (42, 43, 44)
MAX_STEPS = 100
MIN_END_STEP = 50
ACTION_COUNT = 31
MARKOV_PRIOR_STRENGTH = 5.0


def read_sequences(directory: Path) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for path in sorted(directory.glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        sequence = [action_to_index(record["action"][0]) for record in records if record.get("action")]
        if sequence:
            # 与神经基线一致，评测配对键使用课例数值 ID，而不是含学科的文件名。
            result[str(records[0].get("lesson_id", path.stem))] = sequence
    if not result:
        raise RuntimeError(f"目录中没有动作序列：{directory}")
    return result


def stable_seed(seed: int, lesson_id: str, system_id: str) -> int:
    value = f"{seed}|{lesson_id}|{system_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def normalized_weights(counts: Counter[int]) -> list[float]:
    return [float(counts.get(action, 0)) for action in range(ACTION_COUNT)]


def choose(rng: random.Random, weights: list[float], step: int) -> int:
    usable = list(weights)
    if step < MIN_END_STEP:
        usable[END_INDEX] = 0.0
    if sum(usable) <= 0:
        usable = [1.0] * ACTION_COUNT
        if step < MIN_END_STEP:
            usable[END_INDEX] = 0.0
    return rng.choices(range(ACTION_COUNT), weights=usable, k=1)[0]


def rollout(
    system_id: str,
    lesson_id: str,
    seed: int,
    marginal: Counter[int],
    initial: Counter[int],
    transitions: dict[int, Counter[int]],
) -> list[int]:
    rng = random.Random(stable_seed(seed, lesson_id, system_id))
    actions: list[int] = []
    previous: int | None = None
    marginal_total = sum(marginal.values())
    for step in range(1, MAX_STEPS + 1):
        if system_id == "uniform_random":
            weights = [1.0] * ACTION_COUNT
        elif system_id == "expert_frequency":
            weights = normalized_weights(marginal)
        elif system_id == "markov_1":
            local = initial if previous is None else transitions.get(previous, Counter())
            weights = []
            for action in range(ACTION_COUNT):
                prior = marginal.get(action, 0) / max(1, marginal_total)
                weights.append(local.get(action, 0) + MARKOV_PRIOR_STRENGTH * prior)
        else:
            raise ValueError(system_id)
        selected = choose(rng, weights, step)
        actions.append(selected)
        if selected == END_INDEX:
            break
        previous = selected
    return actions


def trajectory(system_id: str, lesson_id: str, seed: int, actions: list[int]) -> dict[str, Any]:
    config = {
        "system_id": system_id,
        "训练数据": "formal/train（测试集严格不可见）",
        "最大步数": MAX_STEPS,
        "最早结束步": MIN_END_STEP,
        "Markov先验强度": MARKOV_PRIOR_STRENGTH if system_id == "markov_1" else None,
    }
    return {
        "system_id": system_id,
        "model_seed": seed,
        "generation_seed": seed,
        "lesson_id": lesson_id,
        "ended_by": "END" if actions[-1] == END_INDEX else "max_steps",
        "steps": len(actions),
        "turn_records": [
            {
                "turn_id": turn_id,
                "selected_action": index_to_action(action),
                "selected_utterance": None,
            }
            for turn_id, action in enumerate(actions, 1)
        ],
        "config": config,
        "config_hash": hashlib.sha256(
            json.dumps(config, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    train = read_sequences(SPLIT_ROOT / "train" / "data")
    test = read_sequences(SPLIT_ROOT / "test" / "data")
    marginal: Counter[int] = Counter()
    initial: Counter[int] = Counter()
    transitions: dict[int, Counter[int]] = defaultdict(Counter)
    for sequence in train.values():
        marginal.update(sequence)
        initial.update(sequence[:1])
        for source, target in zip(sequence, sequence[1:]):
            transitions[source][target] += 1

    model = {
        "训练课例数": len(train),
        "训练动作数": sum(marginal.values()),
        "动作边际计数": {str(key): value for key, value in sorted(marginal.items())},
        "首动作计数": {str(key): value for key, value in sorted(initial.items())},
        "一阶转移计数": {
            str(source): {str(key): value for key, value in sorted(counts.items())}
            for source, counts in sorted(transitions.items())
        },
        "Markov先验强度": MARKOV_PRIOR_STRENGTH,
        "说明": "所有统计量仅由正式训练集计算。",
    }
    write_json(MODEL_PATH, model)

    for system_id in ("uniform_random", "expert_frequency", "markov_1"):
        for seed in SEEDS:
            for lesson_id in sorted(test):
                actions = rollout(system_id, lesson_id, seed, marginal, initial, transitions)
                write_json(
                    OUTPUT_ROOT / system_id / f"seed{seed}" / f"{lesson_id}.json",
                    trajectory(system_id, lesson_id, seed, actions),
                )

    # 该目录仅作为描述性专家参照，不参与模型间显著性检验。
    for lesson_id, sequence in sorted(test.items()):
        actions = sequence[:MAX_STEPS]
        write_json(
            OUTPUT_ROOT / "heldout_expert_reference" / "seed42" / f"{lesson_id}.json",
            trajectory("heldout_expert_reference", lesson_id, 42, actions),
        )
    print(f"已生成：3 个统计基线 × {len(SEEDS)} 个种子 × {len(test)} 个测试课例")
    print(f"专家参照：{len(test)} 个测试课例（仅描述性使用）")


if __name__ == "__main__":
    main()
