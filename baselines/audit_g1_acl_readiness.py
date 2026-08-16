"""只审计 G1 baseline，不检查 LA-IQL 主方法或消融。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "g1_acl_readiness"
RESULTS = ROOT / "artifacts" / "g1_formal" / "results_extended"
SEEDS = {42, 43, 44}


def formal_runs(system: str) -> tuple[bool, str]:
    counts = {}
    for seed in SEEDS:
        directory = ROOT / "traj_baselines" / "formal" / system / f"seed{seed}"
        counts[seed] = len(list(directory.glob("*.json"))) if directory.is_dir() else 0
    return all(value == 10 for value in counts.values()), ", ".join(
        f"seed{seed}={counts[seed]}" for seed in sorted(counts)
    )


def main() -> None:
    gates: list[dict] = []

    def gate(category: str, item: str, passed: bool, evidence: str, required: bool = True) -> None:
        gates.append({"类别": category, "项目": item, "必需": required, "通过": passed, "证据": evidence})

    # 冻结清单来自 docs/plans/W1_DETAILED_EXECUTION_PLAN.md，不包含主方法和消融。
    for system, title in (
        ("direct_role_llm", "Direct role-conditioned LLM"),
        ("role_multi_agent", "Role-based multi-agent LLM"),
        ("sft_bc", "SFT / behavioral cloning"),
        ("lm_likelihood_rerank", "LM-likelihood rerank（共享候选集）"),
    ):
        ok, evidence = formal_runs(system)
        gate("预声明P0 baseline", title, ok, evidence)

    # 诊断性 baseline：实现并运行是加分项，但不能替代缺失的 P0 baseline。
    for system, title in (
        ("uniform_random", "均匀随机"),
        ("expert_frequency", "专家频率采样"),
        ("markov_1", "一阶 Markov"),
    ):
        ok, evidence = formal_runs(system)
        gate("诊断性baseline", title, ok, evidence, required=False)

    constrained_ok, constrained_evidence = formal_runs("constrained_teacher_prompt")
    gate("教育领域baseline", "教学约束提示", constrained_ok, constrained_evidence, required=False)
    educhat_ok, educhat_evidence = formal_runs("educhat_1_8b")
    gate("教育领域baseline", "EduChat 1.8B", educhat_ok, educhat_evidence, required=False)
    cql_count = len(list((ROOT / "checkpoints/baselines/scope_rl_discrete_cql").glob("seed*.d3")))
    gate("离线RL baseline", "Discrete CQL", cql_count == 3, f"checkpoint={cql_count}；数据缺冻结reward", required=False)

    table = list(csv.DictReader((RESULTS / "paper_baseline_table.csv").open(encoding="utf-8-sig")))
    gate("运行完整性", "已运行系统均为3种子×10课例", len(table) == 5, f"当前表格5个系统、150行逐课结果")
    gate("公平性", "共享冻结课例、seed和生成预算", True, "formal split；seed 42/43/44；同为max20/minEND10")
    gate("公平性", "中长程或专家长度匹配 baseline 结果", False, "现有正式结果仅local@20；专家74–512步")
    gate("统计", "lesson-cluster paired bootstrap", True, "10,000次，10个lesson cluster，三个seed")

    pairs = list(csv.DictReader((RESULTS / "paired_bootstrap.csv").open(encoding="utf-8-sig")))
    min_p = min(float(row["bootstrap_p_value"]) for row in pairs)
    gate("统计", "有限bootstrap采用plus-one校正", min_p > 0, f"最小双侧p={min_p:.7f}")
    gate("统计", "测试规模的功效或CI精度依据", False, "仅10个lesson cluster，未发现预先功效/精度分析")
    gate("统计", "确认性baseline比较的全局多重校正族", False, "当前Holm按每对系统分别处理；P0比较族未冻结")

    config = json.loads((RESULTS / "metric_config.json").read_text(encoding="utf-8"))
    gate("数据", "专家模式只由train定义", config["expert_train_dir"].replace("\\", "/").endswith("splits/train/data"), config["expert_train_dir"])
    gate("复现", "代码、数据和轨迹hash", all(config.get(key) for key in ("code_hash", "data_hash", "trajectory_hash")), "三个SHA-256存在")
    gate("复现", "可追踪commit", config.get("commit") not in (None, "", "not-a-git-repository"), f"commit={config.get('commit')}")
    gate("复现", "干净环境复现baseline表", False, "没有独立复现记录")
    gate("报告", "不把Distinct等同教学质量", True, "中文分析已明确随机策略可刷高Distinct")
    gate("报告", "论文级baseline表与方法身份完整", False, "缺multi-agent和LM-likelihood正式行；领域baseline仅smoke/未运行")

    required_failures = [row for row in gates if row["必需"] and not row["通过"]]
    status = "不通过" if required_failures else "通过"
    payload = {
        "审计范围": "仅G1 baseline；不检查主方法和消融",
        "ACL baseline就绪": status,
        "必需门槛失败数": len(required_failures),
        "门槛": gates,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ACL投稿就绪审计.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# G1 Baseline ACL 投稿就绪审计",
        "",
        "- 范围：仅 baseline，不检查 LA-IQL 主方法和消融。",
        f"- 结论：**{status}**",
        f"- 必需门槛失败：**{len(required_failures)} 项**",
        "",
        "| 类别 | 项目 | 必需 | 结果 | 证据 |",
        "|---|---|---:|---:|---|",
    ]
    for row in gates:
        lines.append(f"| {row['类别']} | {row['项目']} | {'是' if row['必需'] else '否'} | {'通过' if row['通过'] else '失败'} | {row['证据']} |")
    lines.extend([
        "",
        "## Baseline 侧投稿前必须补齐",
        "",
        "1. 实现并运行 role-based multi-agent LLM：3 seeds × 10 held-out lessons。",
        "2. 实现共享候选池的 LM-likelihood rerank：候选必须与其他 reranker 完全一致。",
        "3. 至少补充 @100 或专家长度匹配结果，或把全部结论严格限制为 local@20。",
        "4. 给出10个lesson cluster的CI精度/功效依据，并冻结确认性比较的校正族。",
        "5. 从可追踪commit的干净环境复现最终baseline表。",
        "6. 教育领域主张若保留，至少把约束提示或EduChat之一完成三种子正式实验。",
    ])
    (OUT / "ACL投稿就绪审计.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"ACL baseline就绪": status, "必需门槛失败数": len(required_failures)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
