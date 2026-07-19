from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openpyxl import load_workbook

# =========================
# 路径配置
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_ROOT = PROJECT_ROOT / "output"
OUTPUT_ROOT = PROJECT_ROOT / "calculate_output"
TYPE_DIRS = ["type_1", "type_2", "type_3"]
EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xltx", ".xltm"}

# =========================
# 需要识别的字段名
# =========================
FIELD_LABELS = {
    "data45": "ST Debt & Curr. Portion LT Debt",
    "data49": "Total Current Liabilities",
    "data51": "Long-Term Debt",
    "total_assets": "Total Assets",
}

MONTH_PATTERN = re.compile(
    r"^(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)\s*['’]?\d{2,4}$",
    re.IGNORECASE,
)


# =========================
# 工具函数
# =========================
def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).replace("\u2019", "'").replace("\xa0", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text.lower()


def to_number(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        return None

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    text = text.replace(",", "").replace("$", "")
    try:
        number = float(text)
        return -number if negative else number
    except ValueError:
        return None


def max_ignore_none(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None and b is None:
        return None
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def find_header_row(ws) -> Optional[int]:
    best_row = None
    best_count = 0
    max_scan_row = min(ws.max_row, 25)

    for row_idx in range(1, max_scan_row + 1):
        count = 0
        for col_idx in range(2, ws.max_column + 1):
            value = ws.cell(row_idx, col_idx).value
            if value is None:
                continue
            if MONTH_PATTERN.match(str(value).strip().replace("\u2019", "'")):
                count += 1
        if count > best_count:
            best_count = count
            best_row = row_idx

    return best_row if best_count > 0 else None


def find_field_rows(ws) -> Dict[str, Optional[int]]:
    normalized_targets = {key: normalize_text(label) for key, label in FIELD_LABELS.items()}
    found = {key: None for key in FIELD_LABELS}

    for row_idx in range(1, ws.max_row + 1):
        label = normalize_text(ws.cell(row_idx, 1).value)
        for key, target in normalized_targets.items():
            if found[key] is None and label == target:
                found[key] = row_idx

    return found


def extract_records_from_workbook(file_path: Path) -> Tuple[List[Dict[str, object]], Dict[str, Optional[int]], int]:
    wb = load_workbook(file_path, data_only=True)
    ws = wb[wb.sheetnames[0]]

    header_row = find_header_row(ws)
    if header_row is None:
        raise ValueError("未识别到期间表头行")

    field_rows = find_field_rows(ws)
    missing = [FIELD_LABELS[key] for key, row in field_rows.items() if row is None]
    if missing:
        raise ValueError(f"缺少字段: {missing}")

    records: List[Dict[str, object]] = []

    for col_idx in range(2, ws.max_column + 1):
        period_value = ws.cell(header_row, col_idx).value
        if period_value is None:
            continue

        period = str(period_value).replace("\u2019", "'").strip()
        if not period:
            continue
        if not MONTH_PATTERN.match(period):
            continue

        data45 = to_number(ws.cell(field_rows["data45"], col_idx).value)
        data49 = to_number(ws.cell(field_rows["data49"], col_idx).value)
        data51 = to_number(ws.cell(field_rows["data51"], col_idx).value)
        total_assets = to_number(ws.cell(field_rows["total_assets"], col_idx).value)

        short_term_debt = max_ignore_none(data45, data49)
        default_point = (
            short_term_debt + 0.5 * data51
            if short_term_debt is not None and data51 is not None
            else None
        )

        records.append(
            {
                "period": period,
                "data45_st_debt_curr_portion_lt_debt": data45,
                "data49_total_current_liabilities": data49,
                "short_term_debt": short_term_debt,
                "data51_long_term_debt": data51,
                "default_point": default_point,
                "total_assets": total_assets,
            }
        )

    return records, field_rows, header_row


def write_csv(file_path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# =========================
# 主处理逻辑
# =========================
def process_one_file(file_path: Path, out_dir: Path) -> Optional[Dict[str, object]]:
    company_id = file_path.stem
    records, field_rows, header_row = extract_records_from_workbook(file_path)

    output_csv = out_dir / f"{company_id}.csv"
    write_csv(
        output_csv,
        records,
        [
            "period",
            "data45_st_debt_curr_portion_lt_debt",
            "data49_total_current_liabilities",
            "short_term_debt",
            "data51_long_term_debt",
            "default_point",
            "total_assets",
        ],
    )

    latest_snapshot = next(
        (row for row in records if row["default_point"] is not None),
        records[0] if records else None,
    )

    if latest_snapshot is None:
        return None

    latest_snapshot = dict(latest_snapshot)
    latest_snapshot.update(
        {
            "company_id": company_id,
            "source_file": file_path.name,
            "sheet_name": load_workbook(file_path, read_only=True).sheetnames[0],
            "header_row": header_row,
            "row_data45": field_rows["data45"],
            "row_data49": field_rows["data49"],
            "row_data51": field_rows["data51"],
            "row_total_assets": field_rows["total_assets"],
        }
    )
    return latest_snapshot


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    all_latest_rows: List[Dict[str, object]] = []
    latest_snapshot_json: Dict[str, Dict[str, Dict[str, object]]] = {t: {} for t in TYPE_DIRS}
    errors: List[Dict[str, str]] = []

    for type_name in TYPE_DIRS:
        in_dir = INPUT_ROOT / type_name
        out_dir = OUTPUT_ROOT / type_name
        out_dir.mkdir(parents=True, exist_ok=True)

        latest_rows_this_type: List[Dict[str, object]] = []

        if not in_dir.exists():
            errors.append({"type": type_name, "file": "", "error": f"输入文件夹不存在: {in_dir}"})
            continue

        excel_files = sorted([p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in EXCEL_SUFFIXES])

        for file_path in excel_files:
            try:
                latest_row = process_one_file(file_path, out_dir)
                if latest_row is None:
                    continue

                latest_row_with_type = {"type": type_name, **latest_row}
                latest_rows_this_type.append(latest_row_with_type)
                all_latest_rows.append(latest_row_with_type)

                latest_snapshot_json[type_name][file_path.stem] = {
                    "period": latest_row["period"],
                    "data45_st_debt_curr_portion_lt_debt": latest_row["data45_st_debt_curr_portion_lt_debt"],
                    "data49_total_current_liabilities": latest_row["data49_total_current_liabilities"],
                    "short_term_debt": latest_row["short_term_debt"],
                    "data51_long_term_debt": latest_row["data51_long_term_debt"],
                    "default_point": latest_row["default_point"],
                    "total_assets": latest_row["total_assets"],
                }
            except Exception as exc:
                errors.append({"type": type_name, "file": file_path.name, "error": str(exc)})

        # 每个 type 的汇总
        write_csv(
            OUTPUT_ROOT / f"{type_name}_latest_snapshot.csv",
            latest_rows_this_type,
            [
                "type",
                "company_id",
                "period",
                "data45_st_debt_curr_portion_lt_debt",
                "data49_total_current_liabilities",
                "short_term_debt",
                "data51_long_term_debt",
                "default_point",
                "total_assets",
                "source_file",
                "sheet_name",
                "header_row",
                "row_data45",
                "row_data49",
                "row_data51",
                "row_total_assets",
            ],
        )

    # 全部汇总
    write_csv(
        OUTPUT_ROOT / "all_types_latest_snapshot.csv",
        all_latest_rows,
        [
            "type",
            "company_id",
            "period",
            "data45_st_debt_curr_portion_lt_debt",
            "data49_total_current_liabilities",
            "short_term_debt",
            "data51_long_term_debt",
            "default_point",
            "total_assets",
            "source_file",
            "sheet_name",
            "header_row",
            "row_data45",
            "row_data49",
            "row_data51",
            "row_total_assets",
        ],
    )

    with (OUTPUT_ROOT / "latest_snapshot.json").open("w", encoding="utf-8") as f:
        json.dump(latest_snapshot_json, f, ensure_ascii=False, indent=2)

    write_csv(
        OUTPUT_ROOT / "processing_errors.csv",
        errors,
        ["type", "file", "error"],
    )

    print("处理完成")
    print(f"输入目录: {INPUT_ROOT}")
    print(f"输出目录: {OUTPUT_ROOT}")
    print(f"成功公司数: {len(all_latest_rows)}")
    print(f"异常文件数: {len(errors)}")


if __name__ == "__main__":
    main()
