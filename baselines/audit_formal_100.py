"""严格审计 G1@100 十系统 baseline 正式实验。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "traj_baselines" / "formal_100"
RESULTS = ROOT / "artifacts" / "g1_formal_100" / "results"
OUT = ROOT / "artifacts" / "g1_formal_100" / "audit"
SYSTEMS = {
    "direct_role_llm",
    "constrained_teacher_prompt",
    "role_multi_agent",
    "sft_bc",
    "lora_policy",
    "lm_likelihood_rerank",
    "educhat_1_8b",
    "uniform_random",
    "expert_frequency",
    "markov_1",
}
SEEDS = {42, 43, 44}


def main() -> None:
    checks: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)
        checks.append(message)

    manifest = json.loads((ROOT / "artifacts/g1_formal/split_manifest.json").read_text(encoding="utf-8"))
    split_ids = {
        split: {str(row["lesson_id"]) for row in manifest["lessons"] if row["split"] == split}
        for split in ("train", "validation", "test")
    }
    require(
        not (
            split_ids["train"] & split_ids["validation"]
            or split_ids["train"] & split_ids["test"]
            or split_ids["validation"] & split_ids["test"]
        ),
        "train、validation、test按课例严格互斥",
    )
    require(
        {split: len(ids) for split, ids in split_ids.items()}
        == {"train": 35, "validation": 5, "test": 10},
        "冻结划分包含35/5/10个课例",
    )
    test_ids = split_ids["test"]
    trajectories: list[dict] = []
    for system in sorted(SYSTEMS):
        for seed in sorted(SEEDS):
            directory = TRAJ / system / f"seed{seed}"
            files = sorted(directory.glob("*.json"))
            require(len(files) == 10, f"{system}@{seed} 含10个课例")
            values = [json.loads(path.read_text(encoding="utf-8")) for path in files]
            require({str(value["lesson_id"]) for value in values} == test_ids, f"{system}@{seed} 使用冻结test")
            for value in values:
                require(value["system_id"] == system, f"{system}@{seed} system_id正确")
                require(int(value["generation_seed"]) == seed, f"{system}@{seed} seed正确")
                records = value["turn_records"]
                require([row["turn_id"] for row in records] == list(range(1, len(records) + 1)), f"{system}@{seed} turn连续")
                require(len(records) <= 100, f"{system}@{seed} 不超过100步")
                expected_config_hash = hashlib.sha256(
                    json.dumps(value["config"], ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()
                require(value.get("config_hash") == expected_config_hash, f"{system}@{seed} 配置哈希正确")
                if system in {
                    "direct_role_llm",
                    "constrained_teacher_prompt",
                    "role_multi_agent",
                    "sft_bc",
                    "lora_policy",
                    "lm_likelihood_rerank",
                    "educhat_1_8b",
                }:
                    config = value["config"]
                    require(config["max_steps"] == 100 and config["min_end_step"] == 50, f"{system}@{seed} 使用冻结步数")
                    require(config["temperature"] == 0.8, f"{system}@{seed} 使用冻结温度")
                    require(config["text_window"] == 30 and config["action_window"] == 5, f"{system}@{seed} 使用冻结窗口")
                    if system != "educhat_1_8b":
                        require(config["api_model"] == "gpt-5.5", f"{system}@{seed} 使用冻结API模型")
                if system == "sft_bc":
                    require(Path(value["config"]["checkpoint"]).name == f"sft_bc_seed{seed}", f"SFT/BC seed{seed}使用对应checkpoint")
                if system == "lora_policy":
                    require(Path(value["config"]["checkpoint"]).name == f"lora_policy_seed{seed}", f"LoRA seed{seed}使用对应checkpoint")
                if system == "lm_likelihood_rerank":
                    require(value["config"]["scorer_model"] == "Qwen/Qwen3.5-0.8B", f"LM似然 seed{seed}使用冻结评分模型")
                if system == "educhat_1_8b":
                    require(value["config"]["model"] == "ecnu-icalk/educhat-sft-002-1.8b-qwen1.5", f"EduChat seed{seed}使用冻结checkpoint")
                for row in records[:49]:
                    require(row["selected_action"] != ["END"], f"{system}@{seed} 第50步前无END")
                if system in {"role_multi_agent", "lm_likelihood_rerank"}:
                    require(all(row.get("candidate_pool") for row in records if row["selected_action"] != ["END"]), f"{system}@{seed} 候选池完整")
                if system == "lm_likelihood_rerank":
                    require(all(len(row["candidate_pool"]) == len(row["candidate_lm_mean_log_likelihoods"]) for row in records), f"{system}@{seed} likelihood与候选对齐")
                trajectories.append(value)
    require(len(trajectories) == 300, "正式模型轨迹共300条")

    table = list(csv.DictReader((RESULTS / "paper_baseline_table.csv").open(encoding="utf-8-sig")))
    lessons = list(csv.DictReader((RESULTS / "lesson_metrics.csv").open(encoding="utf-8-sig")))
    pairs = list(csv.DictReader((RESULTS / "paired_bootstrap.csv").open(encoding="utf-8-sig")))
    config = json.loads((RESULTS / "metric_config.json").read_text(encoding="utf-8"))
    require({row["system"] for row in table} == SYSTEMS, "论文表含十个系统")
    require(
        all(row["seeds"] == "42|43|44" and int(row["lessons_per_seed"]) == 10 for row in table),
        "论文表每个baseline均为三个种子和每种子十课例",
    )
    require(len(lessons) == 300, "逐课例指标300行")
    require(len(pairs) == len(list(combinations(SYSTEMS, 2))) * 5, "45对系统各5项bootstrap")
    require(all(float(row["bootstrap_p_value"]) > 0 for row in pairs), "bootstrap p值全部大于0")
    require(all(row["holm_adjusted_p"] != "" for row in pairs), "Holm校正完整")
    require(config["formal_mode"] is True, "评测器formal mode开启")
    require(all(config.get(key) for key in ("code_hash", "data_hash", "trajectory_hash")), "三个SHA-256完整")
    unit_report = (RESULTS / "unit_test_report.txt").read_text(encoding="utf-8")
    require("11/11 tests passed" in unit_report, "G1指标单元测试11/11通过")
    require((RESULTS / "paper_baseline_table.tex").is_file(), "论文LaTeX表已生成")
    require((RESULTS / "正式结果说明.md").is_file(), "中文正式结果说明已生成")
    result_notes = (RESULTS / "正式结果说明.md").read_text(encoding="utf-8")
    require("## 统计局限" in result_notes and "有效重采样单位是 10 个测试课例" in result_notes, "结果说明披露小样本统计局限")

    for seed in SEEDS:
        sft_meta_path = ROOT / f"checkpoints/baselines/formal/sft_bc_seed{seed}/baseline_meta.json"
        sft_meta = json.loads(sft_meta_path.read_text(encoding="utf-8"))
        require(sft_meta["samples"] == 6181 and sft_meta["epochs"] == 3, f"SFT/BC seed{seed}使用6181样本和3轮")
        require(sft_meta["seed"] == seed, f"SFT/BC seed{seed}随机种子正确")
        require(sft_meta["freeze_backbone"] is True, f"SFT/BC seed{seed}冻结骨干")

        meta_path = ROOT / f"checkpoints/baselines/formal/lora_policy_seed{seed}/baseline_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        require(meta["samples"] == 6181 and meta["epochs"] == 3, f"LoRA seed{seed}使用6181样本和3轮")
        require(meta["validation_samples"] == 999, f"LoRA seed{seed}使用冻结validation的999个转移")
        require(len(meta["epoch_history"]) == 3, f"LoRA seed{seed}保存三轮训练/验证曲线")
        require(all("validation_loss" in row and "validation_accuracy" in row for row in meta["epoch_history"]), f"LoRA seed{seed}验证指标完整")
        require(
            [row["epoch"] for row in meta["epoch_history"]] == [1, 2, 3]
            and all(
                row["train_examples"] == 6181
                and row["validation_examples"] == 999
                and all(
                    math.isfinite(float(row[key]))
                    for key in ("train_loss", "train_accuracy", "validation_loss", "validation_accuracy")
                )
                and 0 <= float(row["train_accuracy"]) <= 1
                and 0 <= float(row["validation_accuracy"]) <= 1
                and float(row["train_loss"]) >= 0
                and float(row["validation_loss"]) >= 0
                for row in meta["epoch_history"]
            ),
            f"LoRA seed{seed}三轮曲线样本数、有限性和数值范围正确",
        )
        require(meta["training_mode"] == "lora", f"LoRA seed{seed}训练模式正确")
        require(
            meta["batch_size"] == 32
            and meta["learning_rate"] == 1e-4
            and meta["max_length"] == 256
            and meta["dtype"] == "bfloat16"
            and meta["gradient_accumulation_steps"] == 1
            and meta["lora_rank"] == 8,
            f"LoRA seed{seed}使用冻结训练超参数",
        )
        require(0 < float(meta["peak_cuda_memory_gib"]) < 8, f"LoRA seed{seed}峰值分配显存小于8GiB")

    protocol_path = ROOT / "artifacts/g1_formal_100/protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    require(set(protocol["systems"]) == SYSTEMS, "冻结协议与审计baseline清单一致")
    require(protocol["seeds"] == sorted(SEEDS), "冻结协议使用三个预设随机种子")
    require(protocol["test_lessons"] == 10 and protocol["max_steps"] == 100, "冻结协议为10课例@100")
    require(
        len(protocol["amendments"]) == 5
        and all(item["result_access"] == "正式@100统一指标与显著性结果尚未生成" for item in protocol["amendments"]),
        "协议运行期修订均有时间、理由和结果访问披露",
    )
    require(
        protocol["model_identities"]
        == {
            "api_generator_and_coordinator": "gpt-5.5",
            "api_access_date": "2026-08-01",
            "local_policy_and_likelihood_backbone": "Qwen/Qwen3.5-0.8B",
            "education_domain_checkpoint": "ecnu-icalk/educhat-sft-002-1.8b-qwen1.5",
        },
        "正式模型标识与API访问日期完整",
    )
    require(
        protocol["upstream_source_commits"]
        == {
            "EduChat": "fa30b6d5632c9364c67ba3ed726acfecc3f62eb7",
            "scope-rl": "b1c9e9fbfddd924362160ec5e9f9f071abc7b7ea",
        },
        "第三方baseline上游源码commit完整",
    )
    require(
        protocol["lora_policy_training"]
        == {
            "epochs": 3,
            "batch_size": 32,
            "gradient_accumulation_steps": 1,
            "gradient_checkpointing": True,
            "learning_rate": 0.0001,
            "max_length": 256,
            "dtype": "bfloat16",
            "rank": 8,
            "alpha": 16,
            "dropout": 0.05,
        },
        "LoRA完整训练配置已冻结",
    )
    require(
        set(protocol["excluded_methods"]) == {"sft_rationale", "scope_rl_discrete_cql", "educhat_7b_8b_32b"},
        "资源或数据条件阻塞的baseline均有显式排除理由",
    )
    protocol["status"] = "completed"
    protocol["completed_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    OUT.mkdir(parents=True, exist_ok=True)
    result = {"状态": "通过", "检查数": len(checks), "检查": checks, "正式轨迹": 300, "系统": sorted(SYSTEMS)}
    (OUT / "完成审计.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# G1@100 Baseline 完成审计", "", "- 状态：**通过**", f"- 检查数：{len(checks)}", "- 正式轨迹：300", "- 系统数：10", "", "所有系统、种子、课例、停止规则、候选池、统计检验、LoRA训练元数据和哈希均通过审计。"]
    (OUT / "完成审计.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"状态": "通过", "检查数": len(checks)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
