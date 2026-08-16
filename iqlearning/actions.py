"""将数据中的 action 编码为 31 维 policy 索引。"""

from __future__ import annotations

from iqlearning.model import POLICY_DIM

ROLES = ("学生", "老师")

# 与 convert_expert_data.LABEL_TO_SYMBOL 中符号首次出现顺序一致
SYMBOLS = (
    "Ipk",
    "Pk",
    "Ipi",
    "Pi",
    "Ia",
    "An",
    "Ic",
    "Co",
    "Is",
    "Sp",
    "Iu",
    "Up",
    "Ag",
    "Qu",
    "Gu",
)

# 符号到中文名称（与 explain.SYMBOL_MEANINGS / convert_expert_data.LABEL_TO_SYMBOL 一致）
SYMBOL_NAMES: dict[str, str] = {
    "Ipk": "基础知识类提问",
    "Pk": "基础知识类回应",
    "Ipi": "个人观点类提问",
    "Pi": "个人观点类回应",
    "Ia": "分析阐释式提问",
    "An": "分析阐释式回应",
    "Ic": "总结归纳式提问",
    "Co": "总结归纳式回应",
    "Is": "迁移创新式提问",
    "Sp": "迁移创新式回应",
    "Iu": "回应建构式提问",
    "Up": "回应建构式回应",
    "Ag": "认同",
    "Qu": "质疑",
    "Gu": "指导",
    "END": "结束对话",
}

END_INDEX = POLICY_DIM - 1

_ROLE_TO_OFFSET = {role: idx * len(SYMBOLS) for idx, role in enumerate(ROLES)}
_SYMBOL_TO_OFFSET = {symbol: idx for idx, symbol in enumerate(SYMBOLS)}


def action_to_index(action: list[str]) -> int:
    """将单条 action（如 [\"学生\", \"Pk\"] 或 [\"END\"]）映射到 policy 维度索引。"""
    if len(action) == 1 and action[0] == "END":
        return END_INDEX

    if len(action) != 2:
        raise ValueError(f"无法识别的 action 格式: {action!r}")

    role, symbol = action
    if role not in _ROLE_TO_OFFSET:
        raise ValueError(f"未知角色: {role!r}")
    if symbol not in _SYMBOL_TO_OFFSET:
        raise ValueError(f"未知符号: {symbol!r}")

    return _ROLE_TO_OFFSET[role] + _SYMBOL_TO_OFFSET[symbol]


def action_to_label(actions: list[list[str]]) -> int:
    """将样本 action 转为类别索引；多条 action 时取第一条。"""
    if not actions:
        raise ValueError("action 为空，无法构造训练标签")
    return action_to_index(actions[0])


def index_to_action(index: int) -> list[str]:
    """将 policy 维度索引解码为 action（与 action_to_index 互逆）。"""
    if index == END_INDEX:
        return ["END"]
    if index < 0 or index >= POLICY_DIM:
        raise ValueError(f"无效 policy 索引: {index}")

    role_idx, symbol_idx = divmod(index, len(SYMBOLS))
    return [ROLES[role_idx], SYMBOLS[symbol_idx]]


_NAME_TO_SYMBOL = {name: symbol for symbol, name in SYMBOL_NAMES.items()}
_SYMBOL_SET = set(SYMBOLS)


def parse_action_text(text: str) -> list[str] | None:
    """解析 format_action 产出的动作文本，如「学生:指导」或「END:结束对话」。"""
    text = str(text).strip().rstrip("。").strip()
    if not text:
        return None
    if text == "END" or text.startswith("END:"):
        return ["END"]
    if ":" not in text:
        return None
    role, name = text.split(":", 1)
    role = role.strip()
    name = name.strip()
    if role not in ROLES:
        return None
    symbol = _NAME_TO_SYMBOL.get(name)
    if symbol is None and name in _SYMBOL_SET:
        symbol = name
    if symbol is None:
        return None
    return [role, symbol]


def action_text_to_index(text: str) -> int | None:
    """动作文本 → policy 类别索引；无法解析时返回 None。"""
    action = parse_action_text(text)
    if action is None:
        return None
    try:
        return action_to_index(action)
    except ValueError:
        return None
