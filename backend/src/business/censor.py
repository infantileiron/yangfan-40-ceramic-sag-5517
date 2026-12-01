"""量具超量程（右删失）观测的统一口径。

超量程时量具只给出量程上限处的挠度下限 L，真实挠度满足 X >= L；
未标记超量程的到顶读数（例如恰好 100 mm）仍是普通实测值。

输入侧对标记列名与取值保持宽容（新旧 CSV、直接构造的行字典都能识别），
业务内部统一规范化为 ``sag_mm``（下限数值）与 ``overflow``（是否右删失）。
"""
from __future__ import annotations

import math
import re

# 规范内部键名；其余为历史/参考实现可能使用的别名。
OVERFLOW_KEYS = (
    "overflow",
    "out_of_range",
    "outofrange",
    "out_of_range_flag",
    "over_range",
    "overrange",
    "over_range_flag",
    "range_over",
    "censored",
    "censor",
    "is_overflow",
    "overflow_flag",
)
OVERFLOW_HEADERS = {
    key.replace("_", "").lower() for key in OVERFLOW_KEYS
} | {
    "超量程",
    "超量程标记",
    "超量程标志",
    "是否超量程",
    "量程状态",
    "挠度超量程",
    "超量程状态",
    "量具状态",
}

TRUE_TOKENS = {
    "true", "t", "1", "1.0", "yes", "y", "是", "真",
    "超量程", "超量程了", "over", "overflow", "outofrange", "outofrange",
    "overrange", "censored", "右删失", "删失",
}
FALSE_TOKENS = {
    "false", "f", "0", "0.0", "no", "n", "否", "假",
    "正常", "正常读数", "未超量程", "实测", "measured", "",
}

_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def flag_value(value) -> bool:
    """把多种布尔/中文标记归一化为 bool。"""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value)) and float(value) != 0.0
    text = str(value).strip().lower()
    if text in TRUE_TOKENS:
        return True
    if text in FALSE_TOKENS:
        return False
    if "超量程" in text or "删失" in text:
        return True
    # 未知的非空标记按肯定处理，避免静默丢掉超量程记录；
    # CSV 导入层会对无法识别的标记给出明确报错。
    return bool(text)


def strict_flag_value(value, line_label: str | None = None) -> bool:
    """CSV 标记列专用：无法识别的取值直接报错。"""
    if isinstance(value, bool):
        return value
    if value is None or str(value).strip() == "":
        return False
    text = str(value).strip().lower()
    if text in TRUE_TOKENS or "超量程" in text or "删失" in text:
        return True
    if text in FALSE_TOKENS:
        return False
    label = f"（{line_label}）" if line_label else ""
    raise ValueError(f"超量程标记{label}应为 是/否、true/false 或 1/0。")


def row_overflow(row: dict) -> bool:
    """从行字典的任意已知标记键判断是否超量程。"""
    flagged = False
    for key, value in row.items():
        name = str(key).strip()
        compact = name.replace("_", "").replace("-", "").lower()
        if name in OVERFLOW_KEYS or compact in OVERFLOW_HEADERS or name in OVERFLOW_HEADERS:
            if flag_value(value):
                flagged = True
    return flagged


def detect_syntax_flag(text: str) -> bool:
    """识别 ``100+``、``>100``、``≥100``、``100（超量程）`` 等下限写法。"""
    lowered = text.strip().lower()
    if "超量程" in text or "删失" in text:
        return True
    if lowered.startswith(("+", ">", "≥", "gte", "gt")):
        return True
    # 数值后紧跟 + / ＋ 表示“至少该值”。
    if re.search(r"\d(?:\.\d+)?\s*[+＋]$", text.strip()):
        return True
    return False


def parse_lower_bound(value) -> tuple[float, bool]:
    """把挠度单元格解析为 ``(下限数值, 是否超量程)``。

    普通数字返回 ``(float(value), False)``；带超量程语法时返回数值下限与
    ``True``。无法解析时抛出 ``ValueError``。
    """
    if isinstance(value, bool):
        return float(value), False
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("挠度应为有限数字。")
        return number, False
    text = str(value).strip()
    if not text:
        raise ValueError("挠度不能为空。")
    flagged = detect_syntax_flag(text)
    match = _NUMBER_RE.search(text.replace("，", ","))
    if match is None:
        raise ValueError(f"挠度「{text}」应为数字。")
    number = float(match.group(0))
    if not math.isfinite(number):
        raise ValueError("挠度应为有限数字。")
    return number, flagged


def prepare_row(row: dict) -> dict:
    """就地规范化一行观测：``sag_mm`` 为 float 下限，``overflow`` 为 bool。"""
    sag, syntax_flag = parse_lower_bound(row.get("sag_mm"))
    row["sag_mm"] = sag
    row["overflow"] = bool(row_overflow(row) or syntax_flag)
    return row


def observation_parts(item) -> tuple[float, bool]:
    """供拟合/校验函数消费多种输入：数字、行字典或 ``(值, 标记)`` 元组。"""
    if isinstance(item, dict):
        row = prepare_row(dict(item))
        return float(row["sag_mm"]), bool(row["overflow"])
    if isinstance(item, (tuple, list)) and len(item) == 2:
        value, flag = item
        number, syntax_flag = parse_lower_bound(value)
        return number, bool(flag) or syntax_flag
    number, syntax_flag = parse_lower_bound(item)
    return number, syntax_flag
