"""按 SCOPE-RL 官方 README 的 MDPDataset + DiscreteCQL 接口训练离线 RL 基线。

本项目原始专家数据没有 reward。本脚本要求先提供独立、冻结的逐转移奖励文件，防止用
测试结果或 LA-IQL 自身的隐式奖励制造循环比较。无命令行参数，参数集中在常量区。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_DIR = ROOT / "artifacts" / "g1_formal" / "splits" / "train" / "data"
REWARD_FILE = ROOT / "artifacts" / "g1_formal" / "frozen_train_rewards.json"
OUTPUT_DIR = ROOT / "checkpoints" / "baselines" / "scope_rl_discrete_cql"
SEEDS = (42, 43, 44)
N_STEPS = 50_000
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
GAMMA = 0.99
CONSERVATIVE_WEIGHT = 1.0


def state_vector(state: dict) -> np.ndarray:
    """低资源可审计状态：31维历史动作频率 + 轮次与文本长度，共33维。"""
    from iqlearning.actions import action_to_index

    counts = np.zeros(31, dtype=np.float32)
    history = state.get("action_history", [])
    for action in history:
        counts[action_to_index(action)] += 1
    if history:
        counts /= len(history)
    return np.concatenate([counts, np.asarray([min(len(history), 512) / 512, min(len(state.get("text", [])), 512) / 512], dtype=np.float32)])


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from iqlearning.actions import action_to_index

    if not REWARD_FILE.is_file():
        raise FileNotFoundError(
            f"缺少冻结奖励文件 {REWARD_FILE}。格式应为 lesson_id -> 与转移数等长的 reward 数组。"
        )
    reward_map = json.loads(REWARD_FILE.read_text(encoding="utf-8"))
    observations, actions, rewards, terminals = [], [], [], []
    for path in sorted(DATA_DIR.glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        lesson_id = str(records[0].get("lesson_id", path.stem))
        lesson_rewards = reward_map.get(lesson_id)
        if not isinstance(lesson_rewards, list) or len(lesson_rewards) != len(records):
            raise ValueError(f"{lesson_id} 的 reward 数量与 {len(records)} 条转移不一致")
        for index, (record, reward) in enumerate(zip(records, lesson_rewards)):
            observations.append(state_vector(record["state"]))
            actions.append(action_to_index(record["action"][0]))
            rewards.append(float(reward))
            terminals.append(index == len(records) - 1)
    return np.asarray(observations), np.asarray(actions), np.asarray(rewards, dtype=np.float32), np.asarray(terminals, dtype=np.float32)


def main() -> None:
    observations, actions, rewards, terminals = load_dataset()
    # 与 third_party/scope-rl/README.md 官方示例保持相同核心接口。
    from d3rlpy.algos import DiscreteCQLConfig
    from d3rlpy.dataset import MDPDataset
    dataset = MDPDataset(observations=observations, actions=actions, rewards=rewards, terminals=terminals)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        config = DiscreteCQLConfig(
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            gamma=GAMMA,
            alpha=CONSERVATIVE_WEIGHT,
        )
        cql = config.create(device="cuda:0")
        cql.fit(dataset, n_steps=N_STEPS, experiment_name=f"cql_seed{seed}")
        cql.save(str(OUTPUT_DIR / f"seed{seed}.d3"))
    (OUTPUT_DIR / "config.json").write_text(json.dumps({"seeds": SEEDS, "n_steps": N_STEPS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "gamma": GAMMA, "conservative_weight": CONSERVATIVE_WEIGHT, "reward_file": str(REWARD_FILE)}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
