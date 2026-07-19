# -*- coding: utf-8 -*-
"""
批量计算公司过去一年股票收益率（trailing one-year stock return）
公式：RET_it = sum_{k=1}^{12} ln(P_{t-k+1} / P_{t-k}) = ln(P_t / P_{t-12})

目录约定（本文件与 price_data.py 放在同一层级）：
one year stock/
├─ output/
│  ├─ type_1/
│  ├─ type_2/
│  └─ type_3/
├─ calculate_outcome/   <- 本脚本自动创建
├─ price_data.py
└─ 指标计算.py

脚本功能：
1. 批量读取 output/type_1, type_2, type_3 下的全部 Excel 文件
2. 对每个公司计算月度 RET_it 序列
3. 每个公司输出一个同名 CSV，保存完整月度结果
4. 每个 type 额外输出一个 latest_values.csv，保存“最新一个有效 RET_it”
5. 根目录额外输出一个 latest_values.json，结构为：
   {
     "type_1": {"公司ID": 指标值, ...},
     "type_2": {...},
     "type_3": {...}
   }

说明：
- 严格按公式，RET_it 本质上是“公司-月份”指标，不是单一常数。
- 但为了方便后续横截面处理，这里额外提取“最新一个有效值”。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
SOURCE_ROOT = BASE_DIR / "output"
TARGET_ROOT = BASE_DIR / "calculate_outcome"
TYPE_DIRS = ["type_1", "type_2", "type_3"]


def ensure_dirs() -> None:
    TARGET_ROOT.mkdir(parents=True, exist_ok=True)
    for type_name in TYPE_DIRS:
        (TARGET_ROOT / type_name).mkdir(parents=True, exist_ok=True)


def load_price_history(file_path: Path) -> pd.DataFrame:
    """
    读取单个公司的 Price History Excel。

    你的样表里：
    - 第1行是说明文字
    - 第3行才是表头（Date / Price / ...）
    因此用 header=2。
    """
    df = pd.read_excel(file_path, sheet_name=0, header=2)
    df.columns = [str(c).strip() for c in df.columns]

    required_cols = {"Date", "Price"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"缺少必要列 {missing}，文件：{file_path.name}")

    df = df[["Date", "Price"]].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    # 先保留有日期的行，再去掉无价格行
    df = df.dropna(subset=["Date"]).copy()
    df = df.dropna(subset=["Price"]).copy()

    # 只保留正价格，避免 ln 出错
    df = df[df["Price"] > 0].copy()

    # 去重并按日期从新到旧排序（与你现有样表方向一致）
    df = df.sort_values("Date", ascending=False)
    df["Month"] = df["Date"].dt.to_period("M")
    df = df.drop_duplicates(subset=["Month"], keep="first").copy()
    df = df.reset_index(drop=True)

    return df


def calculate_ret_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    对单个公司生成完整的月度 RET_it 序列。

    用“月份匹配”而不是简单“向下第12行”，更稳妥：
    RET_it = ln(P_t / P_{t-12})
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "Date",
                "Month",
                "Price_t",
                "Date_t_minus_12",
                "Price_t_minus_12",
                "RET_it",
            ]
        )

    month_to_price = dict(zip(df["Month"], df["Price"]))
    month_to_date = dict(zip(df["Month"], df["Date"]))

    records: List[Dict] = []
    for _, row in df.iterrows():
        month_t = row["Month"]
        prev_month = month_t - 12
        prev_price = month_to_price.get(prev_month)
        prev_date = month_to_date.get(prev_month)

        ret_value = None
        if prev_price is not None and prev_price > 0:
            ret_value = math.log(row["Price"] / prev_price)

        records.append(
            {
                "Date": row["Date"],
                "Month": str(month_t),
                "Price_t": row["Price"],
                "Date_t_minus_12": prev_date,
                "Price_t_minus_12": prev_price,
                "RET_it": ret_value,
            }
        )

    result = pd.DataFrame(records)
    return result


def get_latest_valid_ret(ret_df: pd.DataFrame) -> Tuple[Optional[float], Optional[pd.Timestamp], Optional[float], Optional[pd.Timestamp], Optional[float]]:
    """
    取“最新一个有效 RET_it”。
    返回：
    (ret_value, date_t, price_t, date_t_minus_12, price_t_minus_12)
    """
    valid = ret_df.dropna(subset=["RET_it"]).copy()
    if valid.empty:
        return None, None, None, None, None

    latest = valid.sort_values("Date", ascending=False).iloc[0]
    return (
        float(latest["RET_it"]),
        latest["Date"],
        float(latest["Price_t"]),
        latest["Date_t_minus_12"],
        float(latest["Price_t_minus_12"]),
    )


def process_one_file(file_path: Path, type_name: str) -> Dict:
    company_id = file_path.stem
    df = load_price_history(file_path)
    ret_df = calculate_ret_series(df)

    # 每个公司输出一个同名 CSV，保留完整月度指标序列
    company_output_path = TARGET_ROOT / type_name / f"{company_id}.csv"
    ret_df.to_csv(company_output_path, index=False, encoding="utf-8-sig")

    latest_ret, date_t, price_t, date_t_minus_12, price_t_minus_12 = get_latest_valid_ret(ret_df)

    return {
        "company_id": company_id,
        "latest_RET_it": latest_ret,
        "latest_date": None if pd.isna(date_t) or date_t is None else str(pd.Timestamp(date_t).date()),
        "latest_price_t": price_t,
        "date_t_minus_12": None if pd.isna(date_t_minus_12) or date_t_minus_12 is None else str(pd.Timestamp(date_t_minus_12).date()),
        "price_t_minus_12": price_t_minus_12,
        "num_months_raw": int(len(df)),
        "num_months_ret_valid": int(ret_df["RET_it"].notna().sum()),
    }


def process_type_folder(type_name: str) -> Tuple[List[Dict], Dict[str, Optional[float]]]:
    source_dir = SOURCE_ROOT / type_name
    if not source_dir.exists():
        print(f"[跳过] 不存在目录：{source_dir}")
        return [], {}

    excel_files = sorted(
        [
            p for p in source_dir.glob("*.xlsx")
            if not p.name.startswith("~$")
        ]
    )

    if not excel_files:
        print(f"[提示] {type_name} 下没有找到 .xlsx 文件")
        return [], {}

    summary_rows: List[Dict] = []
    latest_dict: Dict[str, Optional[float]] = {}

    print(f"\n开始处理 {type_name}，共 {len(excel_files)} 个文件...")
    for idx, file_path in enumerate(excel_files, start=1):
        try:
            result = process_one_file(file_path, type_name)
            summary_rows.append(result)
            latest_dict[result["company_id"]] = result["latest_RET_it"]
            print(f"  [{idx}/{len(excel_files)}] 完成：{file_path.name}")
        except Exception as e:
            print(f"  [{idx}/{len(excel_files)}] 失败：{file_path.name} | 原因：{e}")
            summary_rows.append(
                {
                    "company_id": file_path.stem,
                    "latest_RET_it": None,
                    "latest_date": None,
                    "latest_price_t": None,
                    "date_t_minus_12": None,
                    "price_t_minus_12": None,
                    "num_months_raw": None,
                    "num_months_ret_valid": None,
                    "error": str(e),
                }
            )
            latest_dict[file_path.stem] = None

    # 每个 type 输出一个 summary CSV
    summary_df = pd.DataFrame(summary_rows)
    summary_path = TARGET_ROOT / f"{type_name}_latest_values.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    return summary_rows, latest_dict


def main() -> None:
    ensure_dirs()

    all_latest: Dict[str, Dict[str, Optional[float]]] = {}
    all_summary_rows: List[Dict] = []

    for type_name in TYPE_DIRS:
        summary_rows, latest_dict = process_type_folder(type_name)
        all_latest[type_name] = latest_dict

        for row in summary_rows:
            row = dict(row)
            row["type"] = type_name
            all_summary_rows.append(row)

    # 输出总表 CSV
    all_summary_df = pd.DataFrame(all_summary_rows)
    all_summary_csv = TARGET_ROOT / "all_types_latest_values.csv"
    all_summary_df.to_csv(all_summary_csv, index=False, encoding="utf-8-sig")

    # 输出你说的嵌套字典 JSON
    json_path = TARGET_ROOT / "latest_values.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_latest, f, ensure_ascii=False, indent=2)

    print("\n全部处理完成。")
    print(f"月度公司结果目录：{TARGET_ROOT}")
    print(f"总表 CSV：{all_summary_csv}")
    print(f"嵌套字典 JSON：{json_path}")


if __name__ == "__main__":
    main()
