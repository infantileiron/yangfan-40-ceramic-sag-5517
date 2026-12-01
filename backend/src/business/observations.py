from collections import defaultdict
from dataclasses import dataclass, field

from .censor import prepare_row


@dataclass
class Lane:
    fit: list[float] = field(default_factory=list)
    fit_rows: list[dict] = field(default_factory=list)
    calibration: list[float] = field(default_factory=list)
    calibration_rows: list[dict] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)
    tray_stages: dict[str, str] = field(default_factory=dict)


def read_lanes(rows):
    """按窑道分组并做输入口径校验。

    结构口径错误（样本/穴位重复、托盘跨窑道或跨用途）直接抛出，整个计算单
    失败；某窑道点数/托盘数不足属于“该窑道无法拟合”，由编排层转为整窑道
    补测，而不是让其他窑道一起失败。
    """
    lanes = defaultdict(Lane)
    trays = {}
    pockets = set()
    for row in sorted(rows, key=lambda item: item["sample_id"]):
        row = prepare_row(dict(row))
        label = row["lane"]
        tray = row["tray"]
        stage = row["stage"]
        pocket = row["pocket"]
        if int(pocket) != pocket:
            raise ValueError(f"{row['sample_id']} 的托盘穴位应为整数。")
        if trays.setdefault(tray, (label, stage)) != (label, stage):
            raise ValueError(f"托盘 {tray} 跨窑道或跨拟合、独立校验和待复验分组。")
        if (tray, pocket) in pockets:
            raise ValueError(f"托盘 {tray} 的穴位 {int(pocket)} 重复测量。")
        pockets.add((tray, pocket))
        lane = lanes[label]
        lane.tray_stages[tray] = stage
        if stage == "历史拟合":
            lane.fit.append(row["sag_mm"])
            lane.fit_rows.append(row)
        elif stage == "独立校验":
            lane.calibration.append(row["sag_mm"])
            lane.calibration_rows.append(row)
        else:
            lane.candidates.append(row)
    if not any(lane.candidates for lane in lanes.values()):
        raise ValueError("缺少待安排复验的吊坯。")
    return dict(lanes)


def lane_readiness_issue(lane: Lane, lane_id: str) -> str | None:
    """返回窑道数据量口径问题；无问题返回 None。"""
    fit_trays = sum(stage == "历史拟合" for stage in lane.tray_stages.values())
    blind_trays = sum(stage == "独立校验" for stage in lane.tray_stages.values())
    if len(lane.fit) < 150 or len(lane.calibration) < 60 or fit_trays < 4 or blind_trays < 3:
        return (
            f"{lane_id} 至少需要 4 个拟合托盘及 150 点、3 个校验托盘及 60 点，"
            "数据不足，该窑道托盘全部转补测。"
        )
    return None
