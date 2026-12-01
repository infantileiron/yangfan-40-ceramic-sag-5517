from collections import defaultdict

from .censor import observation_parts

LOCK = "隔离整托"
PRIORITY = "优先复验"
REBASE = "校验偏差待复查"
ROUTINE = "常规复验"
REMEASURE = "补测"
# 派单顺序：风险跨档/兜底的补测最先处理，随后是确定隔离、优先复验、
# 校验偏差复查与常规复验。
ACTIONS = (REMEASURE, LOCK, PRIORITY, REBASE, ROUTINE)

# 窑道级处理状态。
LANE_PASSED = "passed"
LANE_VERIFICATION_FAILED = "verification_failed"
LANE_VERIFICATION_INDETERMINATE = "verification_indeterminate"
LANE_FIT_FAILED = "fit_failed"
LANE_CHECK_ERROR = "verification_error"
LANE_FALLBACK_STATUSES = {
    LANE_FIT_FAILED,
    LANE_CHECK_ERROR,
    LANE_VERIFICATION_INDETERMINATE,
}


def _piece_decision(row, model, probability_limit, lane_status):
    """返回单件的 (decision, probability, extra)。"""
    sag, censored = observation_parts(row)
    probability = model.survival(sag) if model is not None else None
    if lane_status == LANE_VERIFICATION_FAILED:
        # 确定的校验偏差：保持历史口径，整窑道所有坯件走复查。
        return REBASE, probability, {"overflow": censored, "cross_tier": False, "basis": "measured" if not censored else "censored_lower_bound"}
    if lane_status in LANE_FALLBACK_STATUSES:
        # 无法拟合或校验结论不定：该窑道托盘全送补测，记录仍保留尾概率供追溯。
        return REMEASURE, probability, {
            "overflow": censored, "cross_tier": True,
            "basis": "lane_fallback",
        }
    # 校验通过：按尾概率档位判定。
    if censored:
        # 超量程只知道下限 L，故 p_true <= p(L)，p(L) 是尾概率上界。
        if probability is not None and probability <= probability_limit / 4:
            # 上界仍落在隔离线以内：可以确定要隔离。
            return LOCK, probability, {"overflow": True, "cross_tier": False, "basis": "censored_lower_bound"}
        # 上界跨越隔离/优先/常规档位，真实风险档位不定：风险跨档，先补测。
        return REMEASURE, probability, {"overflow": True, "cross_tier": True, "basis": "censored_bound_crosses_tier"}
    if probability is None or probability > probability_limit:
        return ROUTINE, probability, {"overflow": False, "cross_tier": False, "basis": "measured"}
    if probability <= probability_limit / 4:
        return LOCK, probability, {"overflow": False, "cross_tier": False, "basis": "measured"}
    return PRIORITY, probability, {"overflow": False, "cross_tier": False, "basis": "measured"}


def score_rows(lane_id, candidates, model, checks, probability_limit, lane_status=LANE_PASSED, lane_reason=None):
    rows = []
    calibrated = lane_status == LANE_PASSED
    for row in candidates:
        decision, probability, extra = _piece_decision(row, model, probability_limit, lane_status)
        sag, _ = observation_parts(row)
        scored = {
            "sample_id": row["sample_id"], "lane": lane_id, "tray": row["tray"], "pocket": int(row["pocket"]),
            "sag_mm": sag,
            "threshold_mm": round(model.threshold, 5) if model is not None else None,
            "tail_probability": None if probability is None else round(probability, 8),
            "calibrated": calibrated, "decision": decision,
            "overflow": extra["overflow"],
            "out_of_range": extra["overflow"],
            "cross_tier": extra["cross_tier"],
            "probability_basis": extra["basis"],
            "lane_status": lane_status,
            "lane_reason": lane_reason,
        }
        rows.append(scored)
    return rows


def _card_decision(pieces):
    """整托决定：存在可确定隔离的坯件则照常隔离；否则有跨档补测件则整托补测；
    其余按历史的最严档位聚合。"""
    decisions = {piece["decision"] for piece in pieces}
    if LOCK in decisions:
        return LOCK
    if REMEASURE in decisions:
        return REMEASURE
    if PRIORITY in decisions:
        return PRIORITY
    if REBASE in decisions:
        return REBASE
    return ROUTINE


def build_dispatch(rows, signed=()):
    groups = defaultdict(list)
    signed_set = set(signed)
    for row in rows:
        groups[row["lane"], row["tray"]].append(row)
    cards = []
    for (lane, tray), pieces in sorted(groups.items()):
        decision = _card_decision(pieces)
        ordered = sorted(pieces, key=lambda piece: (-piece["sag_mm"], piece["pocket"]))
        remeasure_pockets = [piece["pocket"] for piece in ordered if piece["decision"] == REMEASURE]
        cross_tier_pockets = [piece["pocket"] for piece in ordered if piece.get("cross_tier")]
        overflow_count = sum(1 for piece in ordered if piece.get("overflow"))
        lane_statuses = {piece.get("lane_status", LANE_PASSED) for piece in pieces}
        lane_status = next(iter(lane_statuses)) if len(lane_statuses) == 1 else LANE_PASSED
        reasons = [piece.get("lane_reason") for piece in ordered if piece.get("lane_reason")]
        if decision == REMEASURE and not reasons:
            reason = "托盘含风险跨档的超量程读数，先补测确认档位。"
        else:
            reason = reasons[0] if reasons else None
        cards.append({
            "lane": lane, "tray": tray, "decision": decision,
            "highest_sag_mm": ordered[0]["sag_mm"], "pockets": ordered,
            "signed_pockets": [piece["pocket"] for piece in ordered if piece["sample_id"] in signed_set],
            "overflow_count": overflow_count,
            "cross_tier_pockets": cross_tier_pockets,
            "remeasure_pockets": remeasure_pockets,
            "lane_status": lane_status,
            "reason": reason,
        })
    return sorted(cards, key=lambda card: (ACTIONS.index(card["decision"]), card["lane"], card["tray"]))
