import csv
import hashlib
import io
import json
import math

from src.business.censor import OVERFLOW_HEADERS, parse_lower_bound, strict_flag_value


def _normalize_header(name: str) -> str:
    return name.strip().lower().replace("_", "").replace("-", "").replace(" ", "")


MARKER_HEADER_NAMES = {_normalize_header(name) for name in OVERFLOW_HEADERS}


def parse_csv(contents, columns):
    required_keys = [field["key"] for field in columns if not field.get("optional")]
    try:
        reader = csv.DictReader(io.StringIO(contents.lstrip("\ufeff"), newline=""), strict=True)
        headers = reader.fieldnames
        if headers is None:
            raise ValueError(f"CSV 表头应按此顺序填写：{', '.join(required_keys)}")
        stripped_headers = [header.strip() for header in headers]
        header_set = set(stripped_headers)
        # 旧数据只有六个固定列；新数据允许在末尾（或任意位置）追加超量程标记列，
        # 也允许使用常见别名表头。六个核心列缺一不可，可选列缺失时按无标记处理。
        missing = [key for key in required_keys if key not in header_set]
        if missing:
            raise ValueError(f"CSV 表头应按此顺序填写：{', '.join(required_keys)}")
        marker_header = next(
            (header for header in headers if _normalize_header(header) in MARKER_HEADER_NAMES),
            None,
        )
        rows = []
        seen = set()
        for line, record in enumerate(reader, start=2):
            if len(rows) == 5000:
                raise ValueError("每份数据最多 5,000 条。")
            if None in record or None in record.values():
                raise ValueError(f"第 {line} 行列数与表头不符。")
            sag_field = next(field for field in columns if field["key"] == "sag_mm")
            converted = {
                field["key"]: coerce(record[field["key"]].strip(), field, line)
                for field in columns
                if field["key"] != "sag_mm" and field.get("type") != "flag"
            }
            # 挠度单元格支持 ``100+`` / ``>100`` / ``≥100`` / ``100（超量程）`` 写法；
            # 普通到顶读数（如裸 ``100``）仍按实测值处理。
            sag_raw = record["sag_mm"].strip()
            if not sag_raw:
                raise ValueError(f"第 {line} 行「{sag_field['label']}」不能为空。")
            try:
                sag_value, syntax_overflow = parse_lower_bound(sag_raw)
            except ValueError as exc:
                raise ValueError(f"第 {line} 行「{sag_field['label']}」应为数字。") from exc
            if not math.isfinite(sag_value) or sag_value < sag_field.get("min", -math.inf) or sag_value > sag_field.get("max", math.inf):
                raise ValueError(f"第 {line} 行「{sag_field['label']}」超出允许范围。")
            converted["sag_mm"] = 0.0 if sag_value == 0 else sag_value
            marker_overflow = False
            if marker_header is not None:
                raw_marker = record.get(marker_header)
                marker_overflow = strict_flag_value(
                    "" if raw_marker is None else raw_marker.strip(),
                    f"第 {line} 行",
                )
            overflow = bool(marker_overflow or syntax_overflow)
            # 仅在出现标记列或下限语法时写入规范标记键，保证旧格式行字典与历史完全一致。
            if marker_header is not None or syntax_overflow:
                converted["overflow"] = overflow
            sample = converted["sample_id"]
            if sample in seen:
                raise ValueError(f"第 {line} 行样本编号重复：{sample}")
            seen.add(sample)
            rows.append(converted)
    except csv.Error as exc:
        raise ValueError(f"CSV 格式错误：{exc}") from exc
    if not rows:
        raise ValueError("CSV 至少需要一条记录。")
    return rows


def coerce(value, field, line):
    label = f"第 {line} 行「{field['label']}」"
    if not value:
        if field.get("optional"):
            return None
        raise ValueError(f"{label}不能为空。")
    if field["type"] == "text":
        if len(value) > 120:
            raise ValueError(f"{label}最多 120 字符。")
        if field.get("choices") and value not in field["choices"]:
            raise ValueError(f"{label}应为 {' / '.join(field['choices'])}。")
        return value
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{label}应为数字。") from exc
    if not math.isfinite(number) or number < field.get("min", -math.inf) or number > field.get("max", math.inf):
        raise ValueError(f"{label}超出允许范围。")
    return 0.0 if number == 0 else number


def digest(rows):
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def spreadsheet_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def render_csv(rows, keys, protect=False):
    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, keys, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: spreadsheet_safe(row.get(key, "")) if protect else row.get(key, "") for key in keys})
    return target.getvalue()
