"""Check the probability calibration on trays excluded from fitting.

每个模型反推两个截点（12% 与 6% 尾概率），统计留出校验点超过截点的频率，
其单次 90% Wilson 区间须覆盖模型目标。

超量程校验读数只有挠度下限 L：
- ``L > level``：真实值必然超过截点，计为确定超过；
- ``L <= level``：截点落在未知区间内，该读数“跨截点”，按不确定处理，
  计入不确定数而不是确定的超过/未超过；
- 普通读数按精确值判定。

只要某一级存在跨截点的不确定读数，该级 Wilson 漂移筛查的结论即记为
``uncertain``（Wilson 仍按确定计数计算，并给出 ``a`` 与 ``a+u`` 的计数
包络供诊断）；两级都无不确定读数时，沿用原 90% Wilson 区间覆盖判定。
窑道汇总时确定失败优先，否则任一级不定即整窑道结论不定。
"""
from math import sqrt

from .censor import observation_parts

LEVELS = (0.12, 0.06)
Z = 1.6448536269514722


def wilson(count, n):
    rate = count / n
    denom = 1 + Z * Z / n
    center = (rate + Z * Z / (2 * n)) / denom
    delta = Z * sqrt((rate * (1 - rate) + Z * Z / (4 * n)) / n) / denom
    return max(0.0, center - delta), min(1.0, center + delta)


def classify_level(level, calibration):
    above = below = uncertain = 0
    for item in calibration:
        value, censored = observation_parts(item)
        if not censored:
            if value > level:
                above += 1
            else:
                below += 1
        elif value > level:
            # 下限已严格高于截点：真实挠度必然超截点。
            above += 1
        else:
            # 下限不高于截点，真实值是否越过截点未知。
            uncertain += 1
    return above, below, uncertain


def check_tail(model, calibration):
    observations = list(calibration)
    n = len(observations)
    report = []
    for probability in LEVELS:
        if model.rate <= probability:
            raise ValueError("拟合超阈频率不足以检查预设的两级校验概率。")
        level = model.level(probability)
        above, below, uncertain = classify_level(level, observations)
        lower, upper = wilson(above, n)
        max_lower, max_upper = wilson(above + uncertain, n)
        covers = lower <= probability <= upper

        if uncertain == 0:
            status = "pass" if covers else "fail"
            calibrated = covers
            conclusive = True
        else:
            # 存在跨截点的超量程读数时，超过截点的真实计数不可知，Wilson 漂移
            # 筛查无法给出确定结论：该级校验记为不定，由编排层决定整窑道补测。
            # 包络区间仅用于诊断不确定区间是否足以改变结论。
            status = "uncertain"
            calibrated = False
            conclusive = False

        report.append({
            "expected": probability, "level_mm": round(level, 5),
            "observed": above, "calibration_count": n,
            "observed_rate": round(above / n, 6) if n else 0.0,
            "wilson_lower": round(lower, 6), "wilson_upper": round(upper, 6),
            "calibrated": calibrated,
            # 超量程跨截点的不确定读数与包络区间（诊断与派单兜底使用）。
            "certain_exceedances": above,
            "certain_non_exceedances": below,
            "uncertain_count": uncertain,
            "possible_exceedance_counts": [above, above + uncertain],
            "wilson_min_count": {"count": above, "lower": round(lower, 6), "upper": round(upper, 6)},
            "wilson_max_count": {"count": above + uncertain, "lower": round(max_lower, 6), "upper": round(max_upper, 6)},
            "status": status, "conclusive": conclusive,
            "indeterminate": status == "uncertain",
        })
    return report


def lane_verdict(checks):
    """汇总两级检验：确定失败优先；否则任一级不定则窑道结论不定。"""
    statuses = [item.get("status", "pass" if item.get("calibrated") else "fail") for item in checks]
    if any(status == "fail" for status in statuses):
        return "verification_failed"
    if any(status == "uncertain" for status in statuses):
        return "verification_indeterminate"
    return "passed"
