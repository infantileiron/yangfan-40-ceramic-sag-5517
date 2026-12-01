"""超量程右删失与窑道兜底派单的回归测试。

只覆盖 src.business 纯计算链路，不依赖数据库、Redis 或环境变量。
运行：cd backend && python -m pytest tests/ -q
"""
import sys
from math import log1p
from pathlib import Path
from random import Random

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.business.algorithm import analyze  # noqa: E402
from src.business.calibration import check_tail, classify_level  # noqa: E402
from src.business.demo import demo_rows  # noqa: E402
from src.business.profile import PROFILE  # noqa: E402
from src.business.tail import fit_tail  # noqa: E402
from src.utils.csv_data import parse_csv  # noqa: E402


def hq(p, shift=0.0):
    if p < 0.8:
        return 0.42 + 1.58 * (p / 0.8) + shift
    return 2.0 - 0.92 * log1p(-(p - 0.8) / 0.2) + shift


def build_lane(lane, seed, fit_value=None, extra_cal=None):
    rng = Random(seed)
    rows = []
    fit_vals = [fit_value] * 320 if fit_value is not None else [hq((i + 0.5) / 320) for i in range(320)]
    if fit_value is None:
        rng.shuffle(fit_vals)
    for i, value in enumerate(fit_vals):
        tray = f"{lane}-F{i // 20 + 1:02}"
        rows.append({"sample_id": f"{tray}-{i % 20 + 1:02}", "lane": lane, "tray": tray,
                     "pocket": i % 20 + 1, "stage": "历史拟合", "sag_mm": round(value, 4)})
    cal_vals = [hq((i + 0.5) / 160) for i in range(160)]
    rng.shuffle(cal_vals)
    for i, value in enumerate(cal_vals):
        tray = f"{lane}-C{i // 20 + 1:02}"
        rows.append({"sample_id": f"{tray}-{i % 20 + 1:02}", "lane": lane, "tray": tray,
                     "pocket": i % 20 + 1, "stage": "独立校验", "sag_mm": round(value, 4)})
    if extra_cal:
        rows.extend(extra_cal)
    return rows


def cand(sample, lane, tray, pocket, sag, overflow=None):
    row = {"sample_id": sample, "lane": lane, "tray": tray, "pocket": pocket,
           "stage": "待复验", "sag_mm": sag}
    if overflow is not None:
        row["overflow"] = overflow
    return row


def test_demo_baseline_assertions_unchanged():
    result = analyze(demo_rows(), 0.035)
    by = {row["sample_id"]: row for row in result["rows"]}
    assert by["SW-201-01"]["decision"] == "隔离整托"
    assert 0.0001 <= by["SW-201-01"]["tail_probability"] <= 0.004
    assert by["SW-202-01"]["decision"] == "优先复验"
    assert by["SW-203-01"]["decision"] == "常规复验"
    assert by["SW-201-02"]["tail_probability"] is None
    assert by["SW-501-01"]["calibrated"] is False
    assert by["SW-501-01"]["decision"] == "校验偏差待复查"
    assert {s["lane"]: s["status"] for s in result["calibration_by_lane"]} == {
        "D-02": "passed", "D-05": "verification_failed"}


def test_old_six_column_csv_unmarked_top_reading_is_measured():
    csv_text = (
        "sample_id,lane,tray,pocket,stage,sag_mm\n"
        "O1,OLD,OLD-T1,1,待复验,100\n"
        "O2,OLD,OLD-T1,2,待复验,1.42\n"
    )
    # 只有两条待复验不满足窑道口径 -> 直接构造满足口径的旧格式数据更稳妥：
    rows = parse_csv(
        "sample_id,lane,tray,pocket,stage,sag_mm\n"
        + "\n".join(f"OF{i:03d},OLD,OLD-F{i // 20 + 1:02},{i % 20 + 1},历史拟合,{hq((i+0.5)/320):.4f}"
                    for i in range(320)) + "\n"
        + "\n".join(f"OC{i:03d},OLD,OLD-C{i // 20 + 1:02},{i % 20 + 1},独立校验,{hq((i+0.5)/160):.4f}"
                    for i in range(160)) + "\n"
        + csv_text.split("\n", 1)[1],
        PROFILE["columns"],
    )
    top = next(r for r in rows if r["sample_id"] == "O1")
    assert top["sag_mm"] == 100.0 and "overflow" not in top
    result = analyze(rows, 0.035)
    by = {r["sample_id"]: r for r in result["rows"]}
    assert by["O1"]["decision"] == "隔离整托"
    assert by["O1"]["overflow"] is False


def test_marker_column_aliases_and_syntax():
    text = (
        "sample_id,lane,tray,pocket,stage,sag_mm,out_of_range\n"
        "M1,L,T1,1,历史拟合,100,true\n"
        "M2,L,T1,2,历史拟合,88,否\n"
        "M3,L,T1,3,历史拟合,95+,\n"
    )
    rows = parse_csv(text, PROFILE["columns"])
    assert rows[0]["overflow"] is True
    assert rows[1]["overflow"] is False
    assert rows[2]["overflow"] is True and rows[2]["sag_mm"] == 95.0
    with pytest.raises(ValueError, match="超量程标记"):
        parse_csv(
            "sample_id,lane,tray,pocket,stage,sag_mm,overflow\n"
            "M1,L,T1,1,待复验,10,maybe\n",
            PROFILE["columns"],
        )


def test_censored_observations_enter_fit():
    rows = build_lane("CEN", 7)
    for i in range(5):
        rows[i * 60] = {**rows[i * 60], "overflow": True, "sag_mm": 100.0}
    fit = [r for r in rows if r["stage"] == "历史拟合"]
    model = fit_tail(fit)
    assert model.censored_exceedances == 5
    assert -0.5 <= model.shape <= 1.0 and model.scale > 0


def test_calibration_crossing_cut_is_uncertain_and_lane_falls_back():
    rows = build_lane("UNC", 11, extra_cal=[
        {"sample_id": "UNC-C09-01", "lane": "UNC", "tray": "UNC-C09", "pocket": 1,
         "stage": "独立校验", "sag_mm": 2.4, "overflow": True},
    ])
    rows += [
        cand("UNC-SW1-01", "UNC", "UNC-SW1", 1, 6.7),
        cand("UNC-SW1-02", "UNC", "UNC-SW1", 2, 1.42),
        cand("UNC-SW2-01", "UNC", "UNC-SW2", 1, 4.1),
    ]
    result = analyze(rows, 0.035)
    summary = next(s for s in result["calibration_by_lane"] if s["lane"] == "UNC")
    assert summary["status"] == "verification_indeterminate"
    level12 = next(d for d in summary["diagnostics"] if d["expected"] == 0.12)
    assert level12["uncertain_count"] == 1 and level12["status"] == "uncertain"
    cards = [c for c in result["dispatch"] if c["lane"] == "UNC"]
    assert {c["tray"]: c["decision"] for c in cards} == {
        "UNC-SW1": "补测", "UNC-SW2": "补测"}
    assert len([r for r in result["rows"] if r["lane"] == "UNC"]) == 3


def test_classify_level_handles_censored_bounds():
    model = fit_tail([r for r in build_lane("CLS", 3) if r["stage"] == "历史拟合"])
    level = model.level(0.12)
    above, below, uncertain = classify_level(level, [
        {"sag_mm": level - 1, "overflow": False},
        {"sag_mm": level + 1, "overflow": False},
        {"sag_mm": level + 5, "overflow": True},
        {"sag_mm": level - 0.1, "overflow": True},
    ])
    assert (above, below, uncertain) == (2, 1, 1)


def test_passed_lane_cross_tier_tray_remeasures_but_lock_tray_locks():
    rows = build_lane("GOD", 21)
    rows += [
        cand("GOD-LCK-OV-01", "GOD", "GOD-SW-LCK", 1, 100.0, True),
        cand("GOD-CROSS-OV-01", "GOD", "GOD-SW-CROSS", 1, 4.1, True),
        cand("GOD-MIX-LOCK-01", "GOD", "GOD-SW-MIX", 1, 6.7),
        cand("GOD-MIX-CROSS-02", "GOD", "GOD-SW-MIX", 2, 4.1, True),
        cand("GOD-ROUT-01", "GOD", "GOD-SW-ROUT", 1, 2.66),
        cand("GOD-PRI-01", "GOD", "GOD-SW-PRI", 1, 4.1),
    ]
    result = analyze(rows, 0.035)
    assert next(s for s in result["calibration_by_lane"] if s["lane"] == "GOD")["status"] == "passed"
    cards = {(c["lane"], c["tray"]): c["decision"] for c in result["dispatch"]}
    assert cards[("GOD", "GOD-SW-LCK")] == "隔离整托"
    assert cards[("GOD", "GOD-SW-CROSS")] == "补测"
    assert cards[("GOD", "GOD-SW-MIX")] == "隔离整托"
    assert cards[("GOD", "GOD-SW-ROUT")] == "常规复验"
    assert cards[("GOD", "GOD-SW-PRI")] == "优先复验"
    god_order = [c["decision"] for c in result["dispatch"] if c["lane"] == "GOD"]
    assert god_order[0] == "补测"


def test_unfittable_lane_falls_back_while_other_lane_processes():
    bad = build_lane("BADF", 31, fit_value=5.0)
    bad += [cand("BADF-SW1-01", "BADF", "BADF-SW1", 1, 9.9),
            cand("BADF-SW2-01", "BADF", "BADF-SW2", 1, 7.7)]
    good = build_lane("GOOD2", 41) + [cand("GOOD2-SW1-01", "GOOD2", "GOOD2-SW1", 1, 6.7)]
    result = analyze(bad + good, 0.035)
    statuses = {s["lane"]: s["status"] for s in result["calibration_by_lane"]}
    assert statuses == {"BADF": "fit_failed", "GOOD2": "passed"}
    cards = {(c["lane"], c["tray"]): c["decision"] for c in result["dispatch"]}
    assert cards[("BADF", "BADF-SW1")] == "补测"
    assert cards[("BADF", "BADF-SW2")] == "补测"
    assert cards[("GOOD2", "GOOD2-SW1")] == "隔离整托"
    sample_ids = {r["sample_id"] for r in result["rows"]}
    assert {"BADF-SW1-01", "BADF-SW2-01", "GOOD2-SW1-01"} <= sample_ids
    metrics = {m["label"]: m["value"] for m in result["metrics"]}
    assert metrics["整窑道兜底补测"] == 1 and metrics["补测托盘"] == 2


def test_structural_tray_crossing_still_raises():
    rows = [
        cand("X1", "L1", "T1", 1, 1.0),
        {"sample_id": "X2", "lane": "L2", "tray": "T1", "pocket": 2,
         "stage": "待复验", "sag_mm": 2.0},
    ]
    with pytest.raises(ValueError, match="跨窑道"):
        analyze(rows, 0.035)
