# -*- coding: utf-8 -*-
"""Align monthly TB3MS risk-free rate to each Model A sample date."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from common import FINANCE_GRASP, OUTPUT_DIR, ensure_dirs, month_floor, write_csv
from calc_firm_return_1y import build_firm_return_1y

TB3MS_FILE = FINANCE_GRASP / "3-Month Treasury Bill Rate" / "TB3MS.xlsx"
OUTPUT = OUTPUT_DIR / "tb3ms_aligned.csv"


def load_tb3ms() -> pd.DataFrame:
    df = pd.read_excel(TB3MS_FILE, sheet_name="Monthly")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"observation_date": "tb3ms_date"})
    df["tb3ms_date"] = pd.to_datetime(df["tb3ms_date"], errors="coerce")
    df["tb3ms"] = pd.to_numeric(df["TB3MS"], errors="coerce")
    df = df.dropna(subset=["tb3ms_date"]).sort_values("tb3ms_date")
    return df[["tb3ms_date", "tb3ms"]]


def build_tb3ms_aligned(base: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    ensure_dirs()
    if base is None:
        base = build_firm_return_1y()
    tb = load_tb3ms()
    tb["month"] = tb["tb3ms_date"].dt.to_period("M").dt.to_timestamp()
    tb = tb.drop_duplicates("month", keep="last")

    out = base[["sample_id", "type", "outcome_z", "outcome_name", "company_id", "firm_return_date"]].copy()
    out["reference_date"] = pd.to_datetime(out["firm_return_date"], errors="coerce")
    out["month"] = out["reference_date"].dt.to_period("M").dt.to_timestamp()
    out = out.merge(tb[["month", "tb3ms_date", "tb3ms"]], on="month", how="left")
    out["tb3ms_decimal"] = out["tb3ms"] / 100.0
    out["tb3ms_available"] = out["tb3ms"].notna()
    out = out.drop(columns=["month"])
    write_csv(out, OUTPUT)
    return out


if __name__ == "__main__":
    df = build_tb3ms_aligned()
    print(f"Saved {len(df)} rows to {OUTPUT}")
