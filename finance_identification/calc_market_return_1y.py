# -*- coding: utf-8 -*-
"""
Calculate and align S&P 500 trailing one-year market return.

Important: the existing grasp_data/finance_grasp/return/calculate_output field
named latest_SPX_t is audited here. In the current uploaded project it is almost
identical to firm_return_1y, so it is treated as a legacy/company-return copy,
not as a valid S&P 500 market return.

To compute true market_return_1y, place a FactSet/FRED/Yahoo S&P 500 price
history file at one of these paths:
  grasp_data/finance_grasp/return/market_index/sp500_price_history.xlsx
  grasp_data/finance_grasp/return/market_index/spx_price_history.xlsx
  grasp_data/finance_grasp/return/sp500_price_history.xlsx
  grasp_data/finance_grasp/return/spx_price_history.xlsx
The file must have Date and Price columns, with the same layout as Price History.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from common import FINANCE_GRASP, OUTPUT_DIR, ensure_dirs, write_csv
from calc_firm_return_1y import build_firm_return_1y

LEGACY_SOURCE = FINANCE_GRASP / "return" / "calculate_output" / "all_types_latest_values.csv"
OUTPUT = OUTPUT_DIR / "market_return_1y.csv"

CANDIDATE_INDEX_FILES = [
    FINANCE_GRASP / "return" / "market_index" / "sp500_price_history.xlsx",
    FINANCE_GRASP / "return" / "market_index" / "spx_price_history.xlsx",
    FINANCE_GRASP / "return" / "sp500_price_history.xlsx",
    FINANCE_GRASP / "return" / "spx_price_history.xlsx",
]


def _detect_header_row(excel_path: Path, max_scan_rows: int = 20) -> int:
    preview = pd.read_excel(excel_path, sheet_name=0, header=None, nrows=max_scan_rows)
    for idx in range(len(preview)):
        vals = [str(v).strip().lower() for v in preview.iloc[idx].tolist() if pd.notna(v)]
        if "date" in vals and "price" in vals:
            return idx
    return 2


def _load_price_history(excel_path: Path) -> pd.DataFrame:
    header = _detect_header_row(excel_path)
    df = pd.read_excel(excel_path, sheet_name=0, header=header)
    df.columns = [str(c).strip() for c in df.columns]
    if "Date" not in df.columns or "Price" not in df.columns:
        raise ValueError(f"Index price file lacks Date/Price columns: {excel_path}")
    df = df[["Date", "Price"]].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df = df.dropna(subset=["Date", "Price"])
    df = df[df["Price"] > 0].sort_values("Date")
    df["Month"] = df["Date"].dt.to_period("M")
    monthly = df.groupby("Month", as_index=False).agg(Date=("Date", "max"), Price=("Price", "last"))
    monthly["Month"] = monthly["Date"].dt.to_period("M")
    monthly = monthly.sort_values("Date").reset_index(drop=True)
    monthly["Price_t_minus_12"] = monthly["Price"].shift(12)
    monthly["Date_t_minus_12"] = monthly["Date"].shift(12)
    valid = (monthly["Price"] > 0) & (monthly["Price_t_minus_12"] > 0)
    monthly["market_return_1y"] = np.nan
    monthly.loc[valid, "market_return_1y"] = np.log(monthly.loc[valid, "Price"] / monthly.loc[valid, "Price_t_minus_12"])
    return monthly


def _find_index_file() -> Optional[Path]:
    for p in CANDIDATE_INDEX_FILES:
        if p.exists():
            return p
    return None


def build_market_return_1y(base: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    ensure_dirs()
    if base is None:
        base = build_firm_return_1y()
    out = base[["sample_id", "type", "outcome_z", "outcome_name", "company_id", "firm_return_date", "firm_return_1y"]].copy()
    out["reference_date"] = pd.to_datetime(out["firm_return_date"], errors="coerce")
    out["reference_month"] = out["reference_date"].dt.to_period("M")

    index_file = _find_index_file()
    if index_file is not None:
        idx = _load_price_history(index_file)
        idx["reference_month"] = idx["Month"]
        out = out.merge(
            idx[["reference_month", "Date", "Price", "Date_t_minus_12", "Price_t_minus_12", "market_return_1y"]],
            on="reference_month", how="left"
        )
        out = out.rename(columns={"Date": "market_return_date", "Price": "spx_price_t", "Date_t_minus_12": "spx_date_t_minus_12", "Price_t_minus_12": "spx_price_t_minus_12"})
        out["market_return_source"] = str(index_file.relative_to(FINANCE_GRASP.parent.parent)) if FINANCE_GRASP.parent.parent in index_file.parents else str(index_file)
        out["market_return_available"] = out["market_return_1y"].notna()
    else:
        # Audit the legacy file rather than using it as a valid market index.
        legacy = pd.read_csv(LEGACY_SOURCE) if LEGACY_SOURCE.exists() else pd.DataFrame()
        if not legacy.empty:
            legacy = legacy.rename(columns={"latest_SPX_t": "legacy_latest_SPX_t"})
            legacy["company_id"] = legacy["company_id"].astype(str).str.replace(r"_balance_sheet$", "", regex=True)
            out = out.merge(legacy[["type", "company_id", "legacy_latest_SPX_t"]], on=["type", "company_id"], how="left")
            diff = (pd.to_numeric(out["legacy_latest_SPX_t"], errors="coerce") - pd.to_numeric(out["firm_return_1y"], errors="coerce")).abs()
            duplicate_rate = float((diff < 1e-10).mean()) if len(diff) else np.nan
        else:
            out["legacy_latest_SPX_t"] = np.nan
            duplicate_rate = np.nan
        out["market_return_1y"] = np.nan
        out["market_return_date"] = pd.NaT
        out["spx_price_t"] = np.nan
        out["spx_date_t_minus_12"] = pd.NaT
        out["spx_price_t_minus_12"] = np.nan
        out["market_return_source"] = "MISSING_TRUE_SP500_INDEX_FILE"
        out["market_return_available"] = False
        out["legacy_spx_audit_duplicate_rate_with_firm_return"] = duplicate_rate
        out["market_return_note"] = "Do not use legacy_latest_SPX_t as market return; it duplicates company stock return in current project."

    write_csv(out, OUTPUT)
    return out


if __name__ == "__main__":
    df = build_market_return_1y()
    print(f"Saved {len(df)} rows to {OUTPUT}")
