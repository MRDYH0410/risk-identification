# -*- coding: utf-8 -*-
"""
calculate_indicator.py

用途：
1. 从同级目录下的 output/type_1, output/type_2, output/type_3 中批量读取 Excel
2. 从每个 Excel 中提取 Date 和 Price
3. 若原始数据是日频，则先按“月末收盘价”聚合成月频
4. 计算 trailing one-year market return:
       SPX_t = ln(P_t / P_{t-12})
5. 将结果输出到同级目录下的 calculate_output/type_1, type_2, type_3
6. 输出命名与原 Excel 公司文件名一致，方便后续逐公司并表

说明：
- 即使这是宏观变量，理论上同一个月份对所有公司都相同，
  本脚本仍按你的工程要求为每个公司输出一个同名文件，便于后续流水线处理。
"""

from __future__ import annotations

import json
import math
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


TYPE_FOLDERS = ["type_1", "type_2", "type_3"]
SUPPORTED_EXTS = {".xlsx", ".xls", ".xlsm"}


def project_root() -> Path:
    return Path(__file__).resolve().parent


def detect_header_row(excel_path: Path, max_scan_rows: int = 20) -> int:
    """
    扫描前若干行，定位包含 Date 和 Price 的表头行。
    若找不到，则默认第 3 行（索引=2），兼容你之前导出的常见格式。
    """
    preview = pd.read_excel(excel_path, sheet_name=0, header=None, nrows=max_scan_rows)
    for idx in range(len(preview)):
        row_values = [str(v).strip().lower() for v in preview.iloc[idx].tolist() if pd.notna(v)]
        if "date" in row_values and "price" in row_values:
            return idx
    return 2


def load_price_table(excel_path: Path) -> pd.DataFrame:
    header_row = detect_header_row(excel_path)
    df = pd.read_excel(excel_path, sheet_name=0, header=header_row)

    original_cols = list(df.columns)
    normalized_map = {col: str(col).strip() for col in original_cols}
    df = df.rename(columns=normalized_map)

    if "Date" not in df.columns or "Price" not in df.columns:
        raise ValueError(f"未找到 Date / Price 列。实际列名为: {list(df.columns)}")

    df = df[["Date", "Price"]].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    df = df.dropna(subset=["Date", "Price"]).copy()
    df = df[df["Price"] > 0].copy()

    if df.empty:
        raise ValueError("清洗后没有有效的 Date/Price 数据。")

    return df


def convert_to_month_end(df: pd.DataFrame) -> pd.DataFrame:
    """
    兼容两种情况：
    1. 如果原始已经是月频，结果基本不变
    2. 如果原始是日频，则每个月保留最后一个交易日的收盘价
    """
    df = df.sort_values("Date").copy()
    df["Month"] = df["Date"].dt.to_period("M").astype(str)

    monthly = (
        df.groupby("Month", as_index=False)
        .agg(Date=("Date", "max"), Price=("Price", "last"))
        .sort_values("Date")
        .reset_index(drop=True)
    )
    monthly["Month"] = monthly["Date"].dt.to_period("M").astype(str)
    return monthly


def compute_spx_return(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """
    升序计算：
        SPX_t = ln(P_t / P_{t-12})
    """
    df = monthly_df.sort_values("Date").reset_index(drop=True).copy()
    df["Date_t_minus_12"] = df["Date"].shift(12)
    df["Price_t_minus_12"] = df["Price"].shift(12)

    valid = (
        df["Price"].notna()
        & df["Price_t_minus_12"].notna()
        & (df["Price"] > 0)
        & (df["Price_t_minus_12"] > 0)
    )

    df["SPX_t"] = pd.NA
    df.loc[valid, "SPX_t"] = (
        (df.loc[valid, "Price"] / df.loc[valid, "Price_t_minus_12"])
        .map(math.log)
    )

    df = df.sort_values("Date", ascending=False).reset_index(drop=True)

    return df.rename(columns={"Price": "Price_t"})[
        ["Date", "Month", "Price_t", "Date_t_minus_12", "Price_t_minus_12", "SPX_t"]
    ]


def save_company_output(result_df: pd.DataFrame, out_csv_path: Path) -> None:
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_csv_path, index=False, encoding="utf-8-sig")


def latest_valid_spx(result_df: pd.DataFrame) -> Optional[float]:
    valid = result_df["SPX_t"].dropna()
    if valid.empty:
        return None
    return float(valid.iloc[0])


def process_one_file(excel_path: Path, out_csv_path: Path) -> Tuple[pd.DataFrame, Optional[float]]:
    raw = load_price_table(excel_path)
    monthly = convert_to_month_end(raw)
    result = compute_spx_return(monthly)
    save_company_output(result, out_csv_path)
    return result, latest_valid_spx(result)


def save_summaries(output_root: Path, latest_dict: Dict[str, Dict[str, Optional[float]]]) -> None:
    all_rows: List[Dict[str, object]] = []

    for type_name, company_map in latest_dict.items():
        rows = []
        for company_id, value in sorted(company_map.items()):
            row = {"type": type_name, "company_id": company_id, "latest_SPX_t": value}
            rows.append(row)
            all_rows.append(row)

        pd.DataFrame(rows).to_csv(
            output_root / f"{type_name}_latest_values.csv",
            index=False,
            encoding="utf-8-sig",
        )

    pd.DataFrame(all_rows).to_csv(
        output_root / "all_types_latest_values.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with open(output_root / "latest_values.json", "w", encoding="utf-8") as f:
        json.dump(latest_dict, f, ensure_ascii=False, indent=2)


def save_errors(output_root: Path, errors: List[Dict[str, str]]) -> None:
    pd.DataFrame(errors).to_csv(
        output_root / "processing_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    root = project_root()
    input_root = root / "output"
    calc_root = root / "calculate_output"
    calc_root.mkdir(parents=True, exist_ok=True)

    latest_dict: Dict[str, Dict[str, Optional[float]]] = {t: {} for t in TYPE_FOLDERS}
    errors: List[Dict[str, str]] = []

    total_files = 0
    success_files = 0

    for type_name in TYPE_FOLDERS:
        in_dir = input_root / type_name
        out_dir = calc_root / type_name
        out_dir.mkdir(parents=True, exist_ok=True)

        if not in_dir.exists():
            print(f"[跳过] 输入文件夹不存在: {in_dir}")
            continue

        files = sorted(
            [p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
        )

        print(f"\n=== {type_name} | 检测到 {len(files)} 个Excel文件 ===")

        for excel_path in files:
            total_files += 1
            company_id = excel_path.stem
            out_csv_path = out_dir / f"{company_id}.csv"

            try:
                _, latest_value = process_one_file(excel_path, out_csv_path)
                latest_dict[type_name][company_id] = latest_value
                success_files += 1
                print(f"[完成] {type_name}/{excel_path.name} -> {out_csv_path.name}")
            except Exception as e:
                errors.append(
                    {
                        "type": type_name,
                        "company_id": company_id,
                        "source_file": str(excel_path),
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                    }
                )
                latest_dict[type_name][company_id] = None
                print(f"[失败] {type_name}/{excel_path.name} | {e}")

    save_summaries(calc_root, latest_dict)
    save_errors(calc_root, errors)

    print("\n==============================")
    print(f"总文件数: {total_files}")
    print(f"成功处理: {success_files}")
    print(f"失败数量: {len(errors)}")
    print(f"输出目录: {calc_root}")
    print("==============================")


if __name__ == "__main__":
    main()
