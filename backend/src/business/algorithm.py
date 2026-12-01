from .calibration import check_tail, lane_verdict
from .dispatch import (
    ACTIONS,
    LANE_CHECK_ERROR,
    LANE_FIT_FAILED,
    LANE_PASSED,
    LANE_VERIFICATION_FAILED,
    LANE_VERIFICATION_INDETERMINATE,
    build_dispatch,
    score_rows,
)
from .observations import lane_readiness_issue, read_lanes
from .tail import fit_tail


def _round(value, digits=5):
    return None if value is None else round(value, digits)


def _lane_summary(lane_id, lane, model, checks, status, reason):
    candidate_trays = sorted({row["tray"] for row in lane.candidates})
    summary = {
        "lane": lane_id,
        "status": status,
        "calibrated": status == LANE_PASSED and all(item["calibrated"] for item in checks),
        "conclusive": status not in (LANE_VERIFICATION_INDETERMINATE, LANE_CHECK_ERROR, LANE_FIT_FAILED),
        "reason": reason,
        "threshold_mm": _round(model.threshold) if model is not None else None,
        "tail_fraction": model.rate if model is not None else None,
        "training_points": len(lane.fit),
        "exceedances": model.exceedances if model is not None else 0,
        "censored_exceedances": model.censored_exceedances if model is not None else 0,
        "gpd_shape": _round(model.shape, 6) if model is not None else None,
        "gpd_scale_mm": _round(model.scale, 6) if model is not None else None,
        "diagnostics": checks,
        "candidate_count": len(lane.candidates),
        "candidate_trays": candidate_trays,
        "indeterminate": status == LANE_VERIFICATION_INDETERMINATE,
        "all_trays_remeasure": status in {LANE_FIT_FAILED, LANE_CHECK_ERROR, LANE_VERIFICATION_INDETERMINATE},
    }
    return summary


def _process_lane(lane_id, lane, parameter, scored, summaries):
    # 1) 数据量口径不足：无法拟合，整窑道待复验托盘全送补测。
    issue = lane_readiness_issue(lane, lane_id)
    if issue:
        rows = score_rows(lane_id, lane.candidates, None, [], parameter, LANE_FIT_FAILED, issue)
        scored.extend(rows)
        summaries.append(_lane_summary(lane_id, lane, None, [], LANE_FIT_FAILED, issue))
        return

    # 2) 尾部拟合（含超量程右删失观测）。
    try:
        model = fit_tail(lane.fit_rows)
    except ValueError as exc:
        reason = f"{lane_id} 尾部无法拟合：{exc} 该窑道托盘全部转补测。"
        rows = score_rows(lane_id, lane.candidates, None, [], parameter, LANE_FIT_FAILED, reason)
        scored.extend(rows)
        summaries.append(_lane_summary(lane_id, lane, None, [], LANE_FIT_FAILED, reason))
        return

    # 3) 独立校验（跨截点超量程读数按不确定处理）。
    try:
        checks = check_tail(model, lane.calibration_rows)
    except ValueError as exc:
        reason = f"{lane_id} 独立校验无法完成：{exc} 校验结论不定，该窑道托盘全部转补测。"
        rows = score_rows(lane_id, lane.candidates, model, [], parameter, LANE_CHECK_ERROR, reason)
        scored.extend(rows)
        summaries.append(_lane_summary(lane_id, lane, model, [], LANE_CHECK_ERROR, reason))
        return

    verdict = lane_verdict(checks)
    if verdict == LANE_VERIFICATION_FAILED:
        reason = f"{lane_id} 独立校验未覆盖模型目标，先安排窑道复查；该窑道坯件按校验偏差待复查处理。"
        lane_status = LANE_VERIFICATION_FAILED
    elif verdict == LANE_VERIFICATION_INDETERMINATE:
        reason = f"{lane_id} 存在跨截点的超量程校验读数，校验结论不定，该窑道托盘全部送补测。"
        lane_status = LANE_VERIFICATION_INDETERMINATE
    else:
        reason = None
        lane_status = LANE_PASSED

    rows = score_rows(lane_id, lane.candidates, model, checks, parameter, lane_status, reason)
    scored.extend(rows)
    summaries.append(_lane_summary(lane_id, lane, model, checks, lane_status, reason))


def analyze(rows, parameter):
    lanes = read_lanes(rows)
    scored = []
    summaries = []
    for lane_id, lane in sorted(lanes.items()):
        if not lane.candidates:
            # 没有待复验坯件的窑道不产生派单；其拟合/校验记录仍不影响其他窑道。
            continue
        _process_lane(lane_id, lane, parameter, scored, summaries)
    if not scored:
        raise ValueError("当前参数没有得到可交接的结果。请检查数据并调整参数。")
    scored.sort(key=lambda row: (ACTIONS.index(row["decision"]), -row["sag_mm"], row["sample_id"]))
    dispatch = build_dispatch(scored)
    remeasure_cards = sum(card["decision"] == "补测" for card in dispatch)
    fallback_lanes = sum(item["all_trays_remeasure"] for item in summaries)
    return {
        "summary": f"{len(scored)} 件待复验吊坯，按 {len(dispatch)} 张托盘卡派单。",
        "rows": scored,
        "dispatch": dispatch,
        "metrics": [
            {"label": "拟合窑道", "value": len(summaries)},
            {"label": "校验达标窑道", "value": sum(item["calibrated"] for item in summaries)},
            {"label": "待复验托盘", "value": len(dispatch)},
            {"label": "补测托盘", "value": remeasure_cards},
            {"label": "整窑道兜底补测", "value": fallback_lanes},
        ],
        "notes": [
            "阈值以下只显示常规复验，不外推尾概率。尾概率表示在相同窑道数据中的频率估计。",
            "超量程读数按量具上限的挠度下限作右删失参与尾部拟合；未标记超量程的到顶读数仍按实测值处理。",
            "独立校验中下限跨过截点的超量程读数按不确定处理，Wilson 包络仅作漂移筛查；结论不定或无法拟合的窑道，其待复验托盘全部转补测，其他窑道照常处理。",
            "校验批与拟合批按整托隔离。Wilson 区间是逐点近似，本模拟未估计托盘内相关性。",
            "模型输出用于安排模拟复验和复核，不写生产设备参数。",
        ],
        "calibration_by_lane": summaries, "probability_limit": parameter,
    }
