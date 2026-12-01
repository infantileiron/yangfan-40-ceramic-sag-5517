"""端到端核验：超量程右删失、旧数据兼容、跨截点不确定、跨档补测、
窑道兜底、记录不丢失，以及 SQLite + TestClient 的 HTTP 全链路。

直接运行：python /workspace/verify/check_overrange.py
"""
import csv
import io
import json
import os
import sys
import tempfile
from math import log1p
from random import Random

BACKEND = "/workspace/backend"
sys.path.insert(0, BACKEND)

from src.business.algorithm import analyze  # noqa: E402
from src.business.calibration import check_tail, classify_level, wilson  # noqa: E402
from src.business.censor import observation_parts  # noqa: E402
from src.business.dispatch import ACTIONS, build_dispatch  # noqa: E402
from src.business.profile import PROFILE  # noqa: E402
from src.business.tail import fit_tail  # noqa: E402
from src.utils.csv_data import parse_csv, render_csv  # noqa: E402

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" :: {detail}" if detail and not condition else ""))
    if not condition:
        FAILURES.append(name)


def historical_quantile(p, shift=0.0):
    if p < 0.8:
        return 0.42 + 1.58 * (p / 0.8) + shift
    return 2.0 - 0.92 * log1p(-(p - 0.8) / 0.2) + shift


def build_lane(lane, seed, fit_n=320, cal_n=160, cal_shift=0.0, fit_value=None):
    """生成满足 150/60/4/3 口径的窑道拟合+校验记录。"""
    rng = Random(seed)
    rows = []
    if fit_value is None:
        indexed = [historical_quantile((i + 0.5) / fit_n) for i in range(fit_n)]
        rng.shuffle(indexed)
        fit_values = indexed
    else:
        fit_values = [fit_value] * fit_n
    for i, value in enumerate(fit_values):
        tray = f"{lane}-F{i // 20 + 1:02}"
        pocket = i % 20 + 1
        rows.append({
            "sample_id": f"{tray}-{pocket:02}", "lane": lane, "tray": tray,
            "pocket": pocket, "stage": "历史拟合", "sag_mm": round(value, 4),
        })
    indexed = [historical_quantile((i + 0.5) / cal_n, cal_shift) for i in range(cal_n)]
    rng.shuffle(indexed)
    for i, value in enumerate(indexed):
        tray = f"{lane}-C{i // 20 + 1:02}"
        pocket = i % 20 + 1
        rows.append({
            "sample_id": f"{tray}-{pocket:02}", "lane": lane, "tray": tray,
            "pocket": pocket, "stage": "独立校验", "sag_mm": round(value, 4),
        })
    return rows


def cand(sample, lane, tray, pocket, sag, overflow=None):
    row = {"sample_id": sample, "lane": lane, "tray": tray, "pocket": pocket,
           "stage": "待复验", "sag_mm": sag}
    if overflow is not None:
        row["overflow"] = overflow
    return row


# ---------------------------------------------------------------------------
# 1. 旧数据兼容：六列 CSV、裸 100 到顶读数一律按实测
# ---------------------------------------------------------------------------
old_csv = (
    "sample_id,lane,tray,pocket,stage,sag_mm\n"
    + "\n".join(
        f"OLD-F{i//20+1:02}-{i%20+1:02},OLD,OLD-F{i//20+1:02},{i%20+1},历史拟合,"
        f"{historical_quantile((i+0.5)/320):.4f}"
        for i in range(320)
    ) + "\n"
    + "\n".join(
        f"OLD-C{i//20+1:02}-{i%20+1:02},OLD,OLD-C{i//20+1:02},{i%20+1},独立校验,"
        f"{historical_quantile((i+0.5)/160):.4f}"
        for i in range(160)
    ) + "\n"
    "OLD-T1-01,OLD,OLD-T1,1,待复验,100\n"
    "OLD-T1-02,OLD,OLD-T1,2,待复验,1.42\n"
)
old_rows = parse_csv(old_csv, PROFILE["columns"])
check("旧六列CSV解析无overflow键", all("overflow" not in r for r in old_rows))
top_candidate = next(r for r in old_rows if r["sample_id"] == "OLD-T1-01")
check("未标记的到顶100按实测值", top_candidate["sag_mm"] == 100.0 and "overflow" not in top_candidate)
old_result = analyze(old_rows, 0.035)
by_old = {r["sample_id"]: r for r in old_result["rows"]}
# 100mm 实测极端值 -> 尾概率极小 -> 隔离
check("旧数据到顶读数参与判定为隔离", by_old["OLD-T1-01"]["decision"] == "隔离整托",
      json.dumps(by_old["OLD-T1-01"], ensure_ascii=False))
check("旧数据低读数常规", by_old["OLD-T1-02"]["decision"] == "常规复验")
check("旧数据窑道校验通过", old_result["calibration_by_lane"][0]["status"] == "passed")

# 行字典直接构造时，裸 100 不带标记也必须是实测
v, flag = observation_parts({"sag_mm": 100.0})
check("字典裸100为实测", v == 100.0 and flag is False)
v, flag = observation_parts({"sag_mm": 100.0, "overflow": True})
check("字典overflow标记为删失", v == 100.0 and flag is True)

# ---------------------------------------------------------------------------
# 2. 尾部拟合使用超量程观测（右删失似然路径）
# ---------------------------------------------------------------------------
fit_rows = build_lane("CEN", 7)
# 给 5 条拟合记录打超量程标记，下限 100（超过阈值，进入删失项）
for i in range(5):
    fit_rows[i * 60] = {**fit_rows[i * 60], "overflow": True, "sag_mm": 100.0}
model_cen = fit_tail([r for r in fit_rows if r["stage"] == "历史拟合"])
check("删失拟合记录数被统计", model_cen.censored_exceedances == 5,
      f"cens={model_cen.censored_exceedances}")
check("删失拟合仍产出合法GPD", -0.5 <= model_cen.shape <= 1.0 and model_cen.scale > 0
      and model_cen.threshold > 0)
# 同样数据若把标记行当精确 100 拟合（旧口径），参数应与删失口径不同，
# 甚至触发形状/尺度口径保护——两种情况都证明删失行被正确地以删失项使用。
exact_only = [r["sag_mm"] for r in fit_rows if r["stage"] == "历史拟合"]
print(f"    CEN censored fit: shape={model_cen.shape:.4f} scale={model_cen.scale:.4f} thr={model_cen.threshold:.4f}")
try:
    model_exact = fit_tail(exact_only)
    exact_differs = abs(model_cen.shape - model_exact.shape) > 1e-6 or abs(model_cen.scale - model_exact.scale) > 1e-6
    check("删失口径与精确口径结果不同（确实使用删失项）", exact_differs,
          f"cen=({model_cen.shape:.4f},{model_cen.scale:.4f}) exact=({model_exact.shape:.4f},{model_exact.scale:.4f})")
except ValueError as exc:
    check("把超量程到顶值当精确值会触发口径保护（删失口径可正常拟合）", "超出复验口径" in str(exc), str(exc))

# 无删失路径与历史 scipy 口径一致（演示数据）
from src.business.demo import demo_rows  # noqa: E402
demo_fit = [r["sag_mm"] for r in demo_rows() if r["stage"] == "历史拟合" and r["lane"] == "D-02"]
m_demo = fit_tail(demo_fit)
check("无删失拟合与历史数值一致", abs(m_demo.shape - (-0.030309)) < 1e-5 and abs(m_demo.scale - 0.943904) < 1e-5)

# ---------------------------------------------------------------------------
# 3. 独立校验跨截点读数 -> 不确定；窑道结论不定 -> 整窑道补测
# ---------------------------------------------------------------------------
unc_rows = build_lane("UNC", 11)
# 一条跨 12% 截点的超量程校验读数：下限 2.40 低于该模型截点 ~2.48
unc_rows.append({
    "sample_id": "UNC-C09-01", "lane": "UNC", "tray": "UNC-C09", "pocket": 1,
    "stage": "独立校验", "sag_mm": 2.4, "overflow": True,
})
unc_rows += [
    cand("UNC-SW1-01", "UNC", "UNC-SW1", 1, 6.7),
    cand("UNC-SW1-02", "UNC", "UNC-SW1", 2, 1.42),
    cand("UNC-SW2-01", "UNC", "UNC-SW2", 1, 4.1),
]
unc_result = analyze(unc_rows, 0.035)
unc_summary = next(s for s in unc_result["calibration_by_lane"] if s["lane"] == "UNC")
check("跨截点校验 -> 窑道结论不定", unc_summary["status"] == "verification_indeterminate",
      unc_summary["status"])
level12 = next(d for d in unc_summary["diagnostics"] if d["expected"] == 0.12)
check("12%级报告不确定数=1", level12["uncertain_count"] == 1, json.dumps(level12, ensure_ascii=False))
check("12%级状态uncertain", level12["status"] == "uncertain" and level12["calibrated"] is False)
unc_cards = [c for c in unc_result["dispatch"] if c["lane"] == "UNC"]
check("不定窑道全部托盘补测", all(c["decision"] == "补测" for c in unc_cards) and len(unc_cards) == 2,
      json.dumps([(c["tray"], c["decision"]) for c in unc_cards], ensure_ascii=False))
unc_samples = {r["sample_id"]: r for r in unc_result["rows"] if r["lane"] == "UNC"}
check("不定窑道派单记录不丢失(3件)", len(unc_samples) == 3 and all(r["decision"] == "补测" for r in unc_samples.values()))
check("不定窑道行带lane_reason", all(r["lane_reason"] for r in unc_samples.values()))

# 直接单元测试 classify_level：下限越过截点的删失行算确定超过
model_unc = fit_tail([r for r in unc_rows if r["stage"] == "历史拟合"])
lvl = model_unc.level(0.12)
a, b, u = classify_level(lvl, [
    ("1.0", False) if False else {"sag_mm": lvl - 1, "overflow": False},   # 确定未超过
    {"sag_mm": lvl + 1, "overflow": False},                                 # 确定超过
    {"sag_mm": lvl + 5, "overflow": True},                                  # 下限已越截 -> 确定超过
    {"sag_mm": lvl - 0.1, "overflow": True},                                # 跨截 -> 不确定
])
check("classify_level 三分类", (a, b, u) == (2, 1, 1), f"above={a} below={b} unc={u} level={lvl:.4f}")
lo, hi = wilson(19, 160)
check("Wilson 基线不变", abs(lo - 0.082896) < 1e-5 and abs(hi - 0.167284) < 1e-5)

# ---------------------------------------------------------------------------
# 4. 校验通过后：风险跨档托盘先补测；可确定隔离的照常隔离
# ---------------------------------------------------------------------------
good_rows = build_lane("GOD", 21)
good_rows += [
    # 超量程极端件：下限 100，尾概率上界远低于 1/4 线 -> 确定隔离
    cand("GOD-LCK-OV-01", "GOD", "GOD-SW-LCK", 1, 100.0, True),
    # 超量程跨档件：下限 4.1 -> p上界≈0.01996，落在 (q/4, q] -> 跨档补测
    cand("GOD-CROSS-OV-01", "GOD", "GOD-SW-CROSS", 1, 4.1, True),
    # 混合托：一件精确极端(隔离) + 一件跨档删失 -> 整托仍隔离
    cand("GOD-MIX-LOCK-01", "GOD", "GOD-SW-MIX", 1, 6.7),
    cand("GOD-MIX-CROSS-02", "GOD", "GOD-SW-MIX", 2, 4.1, True),
    # 普通常规件
    cand("GOD-ROUT-01", "GOD", "GOD-SW-ROUT", 1, 2.66),
    # 普通优先件
    cand("GOD-PRI-01", "GOD", "GOD-SW-PRI", 1, 4.1),
]
good_result = analyze(good_rows, 0.035)
good_summary = next(s for s in good_result["calibration_by_lane"] if s["lane"] == "GOD")
check("GOD窑道校验通过", good_summary["status"] == "passed" and good_summary["calibrated"] is True,
      good_summary["status"])
gcards = {c["tray"]: c for c in good_result["dispatch"] if c["lane"] == "GOD"}
check("超量程极端托 -> 隔离整托", gcards["GOD-SW-LCK"]["decision"] == "隔离整托",
      gcards["GOD-SW-LCK"]["decision"])
lck_piece = next(r for r in good_result["rows"] if r["sample_id"] == "GOD-LCK-OV-01")
check("极端删失件尾概率为上界且很小", lck_piece["tail_probability"] is not None and lck_piece["tail_probability"] <= 0.00875,
      str(lck_piece["tail_probability"]))
check("跨档删失托 -> 补测", gcards["GOD-SW-CROSS"]["decision"] == "补测",
      gcards["GOD-SW-CROSS"]["decision"])
cross_piece = next(r for r in good_result["rows"] if r["sample_id"] == "GOD-CROSS-OV-01")
check("跨档件标记cross_tier", cross_piece["cross_tier"] is True and cross_piece["decision"] == "补测"
      and cross_piece["probability_basis"] == "censored_bound_crosses_tier")
check("混合托含确定隔离件 -> 整托隔离", gcards["GOD-SW-MIX"]["decision"] == "隔离整托",
      gcards["GOD-SW-MIX"]["decision"])
mix_cross = next(r for r in good_result["rows"] if r["sample_id"] == "GOD-MIX-CROSS-02")
check("混合托内跨档件仍保留补测决定", mix_cross["decision"] == "补测")
check("常规托 -> 常规复验", gcards["GOD-SW-ROUT"]["decision"] == "常规复验")
check("优先托 -> 优先复验", gcards["GOD-SW-PRI"]["decision"] == "优先复验", gcards["GOD-SW-PRI"]["decision"])
order = [c["decision"] for c in good_result["dispatch"] if c["lane"] == "GOD"]
check("补测卡排在隔离卡之前(先补测)", order[0] == "补测" and order.index("补测") < order.index("隔离整托"), str(order))
check("ACTIONS顺序", ACTIONS[0] == "补测" and ACTIONS[1] == "隔离整托")

# ---------------------------------------------------------------------------
# 5. 无法拟合的窑道：整窑道补测；其他窑道照常；任务整体成功且记录齐全
# ---------------------------------------------------------------------------
bad_fit_rows = build_lane("BADF", 31, fit_value=5.0)  # 拟合值全同 -> 超阈样本为0
bad_fit_rows += [
    cand("BADF-SW1-01", "BADF", "BADF-SW1", 1, 9.9),
    cand("BADF-SW1-02", "BADF", "BADF-SW1", 2, 8.8),
    cand("BADF-SW2-01", "BADF", "BADF-SW2", 1, 7.7),
]
mixed_rows = bad_fit_rows + build_lane("GOOD2", 41) + [
    cand("GOOD2-SW1-01", "GOOD2", "GOOD2-SW1", 1, 6.7),
    cand("GOOD2-SW1-02", "GOOD2", "GOOD2-SW1", 2, 1.42),
]
mixed_result = analyze(mixed_rows, 0.035)
bf = next(s for s in mixed_result["calibration_by_lane"] if s["lane"] == "BADF")
g2 = next(s for s in mixed_result["calibration_by_lane"] if s["lane"] == "GOOD2")
check("拟合失败窑道状态", bf["status"] == "fit_failed" and bf["all_trays_remeasure"] is True, bf["status"])
check("失败原因含诊断", "无法拟合" in bf["reason"])
bf_cards = [c for c in mixed_result["dispatch"] if c["lane"] == "BADF"]
check("拟合失败窑道两张托全补测", len(bf_cards) == 2 and all(c["decision"] == "补测" for c in bf_cards),
      json.dumps([(c["tray"], c["decision"]) for c in bf_cards], ensure_ascii=False))
g2_cards = [c for c in mixed_result["dispatch"] if c["lane"] == "GOOD2"]
check("其他窑道照常处理(隔离托)", len(g2_cards) == 1 and g2_cards[0]["decision"] == "隔离整托",
      json.dumps([(c["tray"], c["decision"]) for c in g2_cards], ensure_ascii=False))
all_samples = {r["sample_id"] for r in mixed_result["rows"]}
for sid in ("BADF-SW1-01", "BADF-SW1-02", "BADF-SW2-01", "GOOD2-SW1-01", "GOOD2-SW1-02"):
    check(f"记录未丢失 {sid}", sid in all_samples)
json.dumps(mixed_result, ensure_ascii=False, allow_nan=False)
check("结果可JSON序列化(无NaN)", True)
metrics = {m["label"]: m["value"] for m in mixed_result["metrics"]}
check("指标: 整窑道兜底=1", metrics["整窑道兜底补测"] == 1, str(metrics))
check("指标: 补测托盘=2", metrics["补测托盘"] == 2, str(metrics))

# 数据量不足窑道同样兜底
small_rows = build_lane("SMALL", 51, fit_n=100, cal_n=40)
small_rows += [cand("SMALL-SW1-01", "SMALL", "SMALL-SW1", 1, 5.0)]
# build_lane 的 tray 数随 n 减少：fit 100 -> 5 托盘(>=4)，cal 40 -> 2 托盘(<3)
small_result = analyze(small_rows, 0.035)
sm = next(s for s in small_result["calibration_by_lane"] if s["lane"] == "SMALL")
check("校验托盘不足 -> fit_failed兜底(口径不足)", sm["status"] == "fit_failed", sm["status"])
check("不足窑道候选托补测", small_result["dispatch"][0]["decision"] == "补测")

# 全局口径错误仍应抛错（结构问题不能被兜底吞掉）
bad_struct = [
    cand("X1", "L1", "T1", 1, 1.0, ),
    {"sample_id": "X2", "lane": "L2", "tray": "T1", "pocket": 2, "stage": "待复验", "sag_mm": 2.0},
]
try:
    analyze(bad_struct, 0.035)
    check("托盘跨窑道结构错误仍抛错", False)
except ValueError as e:
    check("托盘跨窑道结构错误仍抛错", "跨窑道" in str(e))

# ---------------------------------------------------------------------------
# 6. CSV 往返：带标记列的 CSV -> parse_csv -> analyze
# ---------------------------------------------------------------------------
csv_scenario = good_rows + unc_rows + bad_fit_rows
csv_text = render_csv(csv_scenario, [c["key"] for c in PROFILE["columns"]])
parsed = parse_csv(csv_text, PROFILE["columns"])
csv_result = analyze(parsed, 0.035)
dec = {(r["lane"], r["tray"], r["pocket"]): r["decision"] for r in csv_result["rows"]}
check("CSV往返: GOD跨档仍补测", dec[("GOD", "GOD-SW-CROSS", 1)] == "补测")
check("CSV往返: UNC整窑道补测", all(
    r["decision"] == "补测" for r in csv_result["rows"] if r["lane"] == "UNC"))
check("CSV往返: BADF整窑道补测", all(
    r["decision"] == "补测" for r in csv_result["rows"] if r["lane"] == "BADF"))
check("CSV往返: GOD-LCK-OV隔离", dec[("GOD", "GOD-SW-LCK", 1)] == "隔离整托")
# 标记列在 CSV 中应被识别
parsed_cross = next(r for r in parsed if r["sample_id"] == "GOD-CROSS-OV-01")
check("CSV往返: 标记被解析为True", parsed_cross.get("overflow") is True)

print("\n================ 业务规则核验结果 ================")
if FAILURES:
    print(f"{len(FAILURES)} 项失败: {FAILURES}")
    sys.exit(1)
print("全部业务规则核验通过")
