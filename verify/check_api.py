"""HTTP 全链路核验（FastAPI TestClient + SQLite + 真实 executor 落库/产物）。

覆盖：登录、CSV 导入（含超量程标记列）、提交计算、worker claim/execute、
运行详情、领域派单接口、复核签发、handoff.csv 与 analysis.csv 导出、审计。
"""
import json
import os
import shutil
import sys
from math import log1p
from random import Random

VERIFY_DIR = "/tmp/solo-verify"
DB_PATH = f"{VERIFY_DIR}/api.db"
ART_DIR = f"{VERIFY_DIR}/artifacts"
shutil.rmtree(VERIFY_DIR, ignore_errors=True)
os.makedirs(ART_DIR, exist_ok=True)

os.environ["DATABASE_URL"] = f"sqlite:///{DB_PATH}?check_same_thread=False"
os.environ["REDIS_URL"] = "redis://127.0.0.1:6399/0"
os.environ["JWT_SECRET"] = "verify-secret-key-at-least-32-characters-0123456789"
os.environ["JWT_ISSUER"] = "verify-issuer"
os.environ["ARTIFACTS_DIR"] = ART_DIR
os.environ["SEED_DEMO"] = "true"

sys.path.insert(0, "/workspace/backend")

from fastapi.testclient import TestClient  # noqa: E402

from src.main import app  # noqa: E402
from src.services import executor  # noqa: E402
from src.business.profile import PROFILE  # noqa: E402
from src.utils.csv_data import render_csv  # noqa: E402

FAILURES = []


def check(name, condition, detail=""):
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail and not condition else ""))
    if not condition:
        FAILURES.append(name)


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
    for i, v in enumerate(fit_vals):
        tray = f"{lane}-F{i // 20 + 1:02}"
        rows.append({"sample_id": f"{tray}-{i % 20 + 1:02}", "lane": lane, "tray": tray,
                     "pocket": i % 20 + 1, "stage": "历史拟合", "sag_mm": round(v, 4)})
    cal_vals = [hq((i + 0.5) / 160) for i in range(160)]
    rng.shuffle(cal_vals)
    for i, v in enumerate(cal_vals):
        tray = f"{lane}-C{i // 20 + 1:02}"
        rows.append({"sample_id": f"{tray}-{i % 20 + 1:02}", "lane": lane, "tray": tray,
                     "pocket": i % 20 + 1, "stage": "独立校验", "sag_mm": round(v, 4)})
    if extra_cal:
        rows.extend(extra_cal)
    return rows


def cand(sample, lane, tray, pocket, sag, overflow=None):
    row = {"sample_id": sample, "lane": lane, "tray": tray, "pocket": pocket,
           "stage": "待复验", "sag_mm": sag}
    if overflow is not None:
        row["overflow"] = overflow
    return row


scenario = []
# GOD：校验通过，含跨档/确定隔离的超量程候选托
scenario += build_lane("GOD", 21)
scenario += [
    cand("GOD-LCK-OV-01", "GOD", "GOD-SW-LCK", 1, 100.0, True),
    cand("GOD-CROSS-OV-01", "GOD", "GOD-SW-CROSS", 1, 4.1, True),
    cand("GOD-MIX-LOCK-01", "GOD", "GOD-SW-MIX", 1, 6.7),
    cand("GOD-MIX-CROSS-02", "GOD", "GOD-SW-MIX", 2, 4.1, True),
    cand("GOD-ROUT-01", "GOD", "GOD-SW-ROUT", 1, 2.66),
    cand("GOD-PRI-01", "GOD", "GOD-SW-PRI", 1, 4.1),
]
# UNC：校验批含跨截点超量程读数 -> 结论不定 -> 整窑道补测
scenario += build_lane("UNC", 11, extra_cal=[
    {"sample_id": "UNC-C09-01", "lane": "UNC", "tray": "UNC-C09", "pocket": 1,
     "stage": "独立校验", "sag_mm": 2.4, "overflow": True},
])
scenario += [
    cand("UNC-SW1-01", "UNC", "UNC-SW1", 1, 6.7),
    cand("UNC-SW1-02", "UNC", "UNC-SW1", 2, 1.42),
    cand("UNC-SW2-01", "UNC", "UNC-SW2", 1, 4.1),
]
# BADF：拟合值全同 -> 无法拟合 -> 整窑道补测
scenario += build_lane("BADF", 31, fit_value=5.0)
scenario += [
    cand("BADF-SW1-01", "BADF", "BADF-SW1", 1, 9.9),
    cand("BADF-SW1-02", "BADF", "BADF-SW1", 2, 8.8),
    cand("BADF-SW2-01", "BADF", "BADF-SW2", 1, 7.7),
]

csv_text = render_csv(scenario, [c["key"] for c in PROFILE["columns"]])

with TestClient(app) as client:
    # 未认证访问被拒
    r = client.get("/api/domain/sag-tray-dispatch/whatever")
    check("领域接口需要登录", r.status_code == 401, str(r.status_code))

    r = client.post("/api/auth/login", json={"email": "analyst@demo.local", "password": "Yangfan-demo-2026"})
    check("分析员登录", r.status_code == 200, r.text)
    analyst_token = r.json()["token"]
    ah = {"Authorization": f"Bearer {analyst_token}"}

    r = client.post("/api/datasets", headers=ah, json={"name": "verify-overrange-scenario", "csv": csv_text})
    check("导入含标记列CSV", r.status_code == 200, r.text[:500])
    dataset_id = r.json()["id"]
    check("导入行数=场景行数", r.json()["count"] == len(scenario), f"{r.json().get('count')} vs {len(scenario)}")

    # 重复内容哈希去重
    r2 = client.post("/api/datasets", headers=ah, json={"name": "dup", "csv": csv_text})
    check("同内容登记一次(created=false)", r2.status_code == 200 and r2.json()["created"] is False)

    r = client.post("/api/runs", headers=ah, json={"dataset_id": dataset_id, "label": "超量程规则核验", "parameter": 0.035})
    check("提交计算 202", r.status_code == 202, r.text)
    run_id = r.json()["id"]
    check("运行初始 queued", r.json()["status"] == "queued")

    # 直接驱动 worker 的 claim/execute（与容器内 worker 同一代码路径）
    job = executor.claim()
    check("worker领到任务", job is not None and job[0] == run_id)
    executor.execute(job)

    r = client.get(f"/api/runs/{run_id}", headers=ah)
    check("运行详情 200", r.status_code == 200, r.text[:300])
    run = r.json()
    check("运行成功", run["status"] == "succeeded", f"status={run['status']} error={run.get('error')}")
    result = run["result"]
    check("结果含dispatch卡片(9张托卡)", len(result.get("dispatch", [])) == 9, f"cards={len(result.get('dispatch', []))}")
    metrics = {m["label"]: m["value"] for m in result["metrics"]}
    check("指标补测托盘=4(GOD-CROSS+UNC2+BADF2? 实际: CROSS1+UNC2+BADF2=5)",
          metrics["补测托盘"] == 5, str(metrics))
    check("指标整窑道兜底=2(UNC+BADF)", metrics["整窑道兜底补测"] == 2, str(metrics))

    lane_status = {s["lane"]: s["status"] for s in result["calibration_by_lane"]}
    check("三窑道状态", lane_status == {"GOD": "passed", "UNC": "verification_indeterminate", "BADF": "fit_failed"},
          str(lane_status))

    r = client.get(f"/api/domain/sag-tray-dispatch/{run_id}", headers=ah)
    check("领域派单接口 200", r.status_code == 200, r.text[:300])
    payload = r.json()
    cards = {(c["lane"], c["tray"]): c["decision"] for c in payload["tray_dispatch"]}
    expected_cards = {
        ("GOD", "GOD-SW-LCK"): "隔离整托",
        ("GOD", "GOD-SW-CROSS"): "补测",
        ("GOD", "GOD-SW-MIX"): "隔离整托",
        ("GOD", "GOD-SW-ROUT"): "常规复验",
        ("GOD", "GOD-SW-PRI"): "优先复验",
        ("UNC", "UNC-SW1"): "补测",
        ("UNC", "UNC-SW2"): "补测",
        ("BADF", "BADF-SW1"): "补测",
        ("BADF", "BADF-SW2"): "补测",
    }
    for key, want in expected_cards.items():
        check(f"派单卡 {key} = {want}", cards.get(key) == want, f"got {cards.get(key)}")
    # 排序：补测卡在最前
    decisions_order = [c["decision"] for c in payload["tray_dispatch"]]
    check("派单排序补测优先", decisions_order[0] == "补测", str(decisions_order))
    # 卡片携带跨档穴位信息
    cross_card = next(c for c in payload["tray_dispatch"] if c["tray"] == "GOD-SW-CROSS")
    check("跨档卡含cross_tier_pockets", cross_card["cross_tier_pockets"] == [1], str(cross_card["cross_tier_pockets"]))

    # 分析员导出明细 CSV
    r = client.get(f"/api/runs/{run_id}/csv", headers=ah)
    check("analysis.csv 200", r.status_code == 200 and "text/csv" in r.headers.get("content-type", ""), r.text[:200])
    detail_lines = r.content.decode("utf-8-sig").strip().splitlines()
    check("明细CSV表头含overflow", "overflow" in detail_lines[0], detail_lines[0])
    check("明细CSV 12行数据", len(detail_lines) == 13, f"lines={len(detail_lines)}")
    check("明细CSV含补测决定", any(line.endswith("True") or ",补测," in line or "补测" in line for line in detail_lines[1:]))

    # 复核员登录并签发全部样本
    r = client.post("/api/auth/login", json={"email": "reviewer@demo.local", "password": "Yangfan-demo-2026"})
    check("复核员登录", r.status_code == 200, r.text)
    rh = {"Authorization": f"Bearer {r.json()['token']}"}
    all_samples = [row["sample_id"] for row in result["rows"]]
    r = client.post(f"/api/runs/{run_id}/review", headers=rh,
                    json={"decision": "approve", "samples": all_samples, "note": "核验超量程规则，签发隔离与补测清单。"})
    check("复核签发 201", r.status_code == 201, r.text[:400])
    review_id = r.json()["id"]

    # 重复签发被拒
    r = client.post(f"/api/runs/{run_id}/review", headers=rh,
                    json={"decision": "approve", "samples": ["GOD-ROUT-01"], "note": "重复签发应当被拒绝。"})
    check("重复签发 409", r.status_code == 409, str(r.status_code))

    # 签审样本不属于本次计算 -> 422
    r = client.post("/api/runs", headers=ah, json={"dataset_id": dataset_id, "label": "r2", "parameter": 0.035})
    run2 = r.json()["id"]
    job2 = executor.claim()
    executor.execute(job2)
    r = client.post(f"/api/runs/{run2}/review", headers=rh,
                    json={"decision": "approve", "samples": ["NOT-A-SAMPLE"], "note": "非法样本应当被拒绝。"})
    check("非法签审样本 422", r.status_code == 422, str(r.status_code))

    # handoff.csv（已签发）
    r = client.get(f"/api/runs/{run_id}/handoff.csv", headers=rh)
    check("handoff.csv 200", r.status_code == 200 and "text/csv" in r.headers.get("content-type", ""), r.text[:200])
    hand_lines = r.content.decode("utf-8-sig").strip().splitlines()
    check("handoff 表头含reviewer/review_note/overflow",
          all(k in hand_lines[0] for k in ("reviewer", "review_note", "overflow")), hand_lines[0])
    check("handoff 含全部12条签发记录", len(hand_lines) == 13, f"lines={len(hand_lines)}")
    check("handoff 含补测记录", "补测" in r.text)

    # 未签发的 run2 不能下载 handoff
    r = client.get(f"/api/runs/{run2}/handoff.csv", headers=rh)
    check("未签发handoff 409", r.status_code == 409, str(r.status_code))

    # 审计记录
    r = client.get("/api/audit", headers=ah)
    actions = {e["action"] for e in r.json()}
    check("审计含导入/排队/成功/签发",
          {"dataset_imported", "run_queued", "run_succeeded", "review_approve"} <= actions, str(sorted(actions)))

    # 只读观察员可读取领域结果
    r = client.post("/api/auth/login", json={"email": "viewer@demo.local", "password": "Yangfan-demo-2026"})
    vh = {"Authorization": f"Bearer {r.json()['token']}"}
    r = client.get(f"/api/domain/sag-tray-dispatch/{run_id}", headers=vh)
    check("观察员可读派单", r.status_code == 200, str(r.status_code))

    # ------------------------------------------------------------------
    # 种子演示数据走同一链路：内置 profile 断言必须继续成立
    # ------------------------------------------------------------------
    r = client.get("/api/datasets", headers=ah)
    seed_ds = next(d for d in r.json() if d["name"] == PROFILE["seed_name"])
    r = client.post("/api/runs", headers=ah, json={"dataset_id": seed_ds["id"], "label": "demo回归", "parameter": 0.035})
    seed_run = r.json()["id"]
    job3 = executor.claim()
    check("种子任务被领取", job3 is not None and job3[0] == seed_run)
    executor.execute(job3)
    r = client.get(f"/api/domain/sag-tray-dispatch/{seed_run}", headers=ah)
    check("种子领域接口 200", r.status_code == 200, r.text[:300])
    seed_payload = r.json()
    seed_rows = {row["sample_id"]: row for row in seed_payload["rows"]}
    checks = PROFILE["verification"]["assertions"]
    for a in checks:
        row = seed_rows[a["sample_id"]]
        key = a["key"]
        got = row.get(key)
        if "value" in a:
            ok = got == a["value"]
        elif "min" in a:
            ok = isinstance(got, (int, float)) and a["min"] <= got <= a["max"]
        else:
            ok = False
        check(f"种子断言 {a['sample_id']}.{key}", ok, f"got={got!r} want={a.get('value', (a.get('min'), a.get('max')))}")

print("\n================ HTTP 全链路核验结果 ================")
if FAILURES:
    print(f"{len(FAILURES)} 项失败: {FAILURES}")
    sys.exit(1)
print("全部 HTTP 链路核验通过")
